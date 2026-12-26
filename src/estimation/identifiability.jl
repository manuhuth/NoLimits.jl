export NullDirection
export RandomEffectInformation
export IdentifiabilityReport
export identifiability_report

using ForwardDiff
using LinearAlgebra
using Random
using SciMLBase
using ComponentArrays

"""
    NullDirection{L}

A direction in the fixed-effect parameter space along which the objective function
is (numerically) flat, indicating a potential non-identifiability.

Fields:
- `singular_value::Float64`: the singular value associated with this direction.
- `vector::Vector{Float64}`: the null-space direction on the transformed scale.
- `loadings::L`: per-parameter loadings showing which parameters contribute to the
  direction.
"""
struct NullDirection{L}
    singular_value::Float64
    vector::Vector{Float64}
    loadings::L
end

"""
    RandomEffectInformation

Fisher information analysis of the random-effects contribution for a single batch of
individuals, as computed within [`identifiability_report`](@ref).

Fields:
- `batch::Int`: batch index.
- `n_latent::Int`: number of latent (random-effect) dimensions in the batch.
- `labels::Vector{String}`: human-readable labels for each latent dimension.
- `singular_values::Vector{Float64}`: singular values of the RE information matrix.
- `eigenvalues::Vector{Float64}`: eigenvalues of the RE information matrix.
- `rank::Int`: numerical rank.
- `nullity::Int`: dimension of the null space.
- `tolerance::Float64`: tolerance used for rank determination.
- `condition_number::Float64`: ratio of the largest to smallest eigenvalue.
- `positive_definite::Bool`: whether the information matrix is numerically PD.
"""
struct RandomEffectInformation
    batch::Int
    n_latent::Int
    labels::Vector{String}
    singular_values::Vector{Float64}
    eigenvalues::Vector{Float64}
    rank::Int
    nullity::Int
    tolerance::Float64
    condition_number::Float64
    positive_definite::Bool
end

"""
    IdentifiabilityReport{U, T, S}

Result of [`identifiability_report`](@ref). Contains the Hessian of the objective at the
evaluation point, the spectral decomposition of the matrix the verdict is based on, and a
local identifiability verdict.

At a stationary point of the objective the verdict uses the Hessian. Away from one (the
default `at = :start`, or a custom point) the Hessian also carries a residual-weighted
curvature term that can fill a non-identifiable direction, so the verdict uses an
information matrix valid there instead: the sum of the outer products of the
per-individual scores (per-batch for `Laplace`/`FOCEI`), plus the Hessian of the prior,
`penalty` and `extra_objective` terms. `settings.information` names the matrix used.

Fields:
- `method::Symbol`: estimation method used (`:mle`, `:map`, `:laplace`, or `:focei`).
- `objective::Symbol`: objective evaluated (`:likelihood`, `:posterior`, or
  `:laplace_likelihood`).
- `at::Symbol`: where the Hessian was evaluated (`:start`, `:fit`, or `:custom` for a
  user-supplied point).
- `point_untransformed`: parameter values on the natural scale.
- `point_transformed`: parameter values on the transformed scale.
- `free_parameters::Vector{Symbol}`: names of the free (non-constant) parameters.
- `hessian::Matrix{Float64}`: Hessian of the objective on the transformed scale.
- `singular_values`, `eigenvalues`: spectral decomposition of the correlation-scaled
  matrix `D^-1/2 M D^-1/2` with `D = |diag(M)|`, so that rank and conditioning do not
  depend on the units of the parameters. `M` is the Hessian at a stationary point and
  the information matrix otherwise (see above).
- `rank::Int`, `nullity::Int`: numerical rank and null-space dimension. Only eigenvalues
  above the tolerance count towards the rank; a negative eigenvalue counts as a null
  direction.
- `tolerance::Float64`: tolerance used for rank determination.
- `condition_number::Float64`: ratio of the largest to smallest singular value of the
  scaled matrix, `Inf` when the rank is not full. The condition number of the unscaled
  Hessian is `settings.raw_condition_number`.
- `locally_identifiable::Bool`: `true` if the matrix has full rank (nullity = 0).
- `positive_definite::Bool`: `true` if the scaled Hessian of the objective is positive
  definite at the point. It is `false` at a saddle point and typically away from a
  minimum. It does not test stationarity: at a non-stationary point with a positive
  definite Hessian it is `true`; `settings.stationary` reports stationarity.
- `null_directions::Vector{NullDirection}`: directions of non-identifiability.
- `random_effect_information::Vector{RandomEffectInformation}`: per-batch RE information.
- `settings::S`: NamedTuple of the tolerances and backend settings used, and
  `information` (`:hessian` or `:score_outer_product`), `stationary::Bool` and
  `scaled_gradient` (the largest `|g_j| / sqrt(|H_jj|)`, a Newton step in standard-error
  units) of the stationarity check.
"""
struct IdentifiabilityReport{U, T, S}
    method::Symbol
    objective::Symbol
    at::Symbol
    point_untransformed::U
    point_transformed::T
    free_parameters::Vector{Symbol}
    hessian::Matrix{Float64}
    singular_values::Vector{Float64}
    eigenvalues::Vector{Float64}
    rank::Int
    nullity::Int
    tolerance::Float64
    condition_number::Float64
    locally_identifiable::Bool
    positive_definite::Bool
    null_directions::Vector{NullDirection}
    random_effect_information::Vector{RandomEffectInformation}
    settings::S
end

@inline _has_random_effects(dm::DataModel) = !isempty(get_re_names(get_random(get_model(dm))))

function _ident_method_symbol(method)
    method isa MLE && return :mle
    method isa MAP && return :map
    method isa Laplace && return :laplace
    method isa FOCEI && return :focei
    error("Unsupported method $(typeof(method)) for identifiability_report.")
end

function _resolve_ident_method(
        dm::DataModel, method_spec; ode_args::Tuple = (), ode_kwargs::NamedTuple = NamedTuple()
    )
    method_spec = _as_symbol(method_spec)
    if method_spec isa Symbol
        method_spec === :auto && return _has_random_effects(dm) ?
            _default_re_approx(dm; ode_args = ode_args, ode_kwargs = ode_kwargs) : MLE()
        method_spec === :mle && return MLE()
        method_spec === :map && return MAP()
        method_spec === :laplace && return Laplace()
        method_spec === :focei && return FOCEI()
        error("Unknown identifiability method $(method_spec). Use :auto, :mle, :map, :laplace, or :focei.")
    end
    if method_spec isa Union{MLE, MAP, Laplace, FOCEI}
        return method_spec
    end
    method_spec isa _MethodChain &&
        throw(ArgumentError("identifiability_report needs the objective of one method, not a chain of methods. Pass the last method of the chain, or the fit."))
    error("Unsupported method specification $(typeof(method_spec)) for identifiability_report.")
end

function _validate_ident_method(dm::DataModel, method, hessian_backend::Symbol = :auto)
    _check_re_correlation(dm, "identifiability_report")
    hessian_backend === :forwarddiff && method isa Union{Laplace, FOCEI} &&
        throw(_re_forwarddiff_error(method))
    has_re = _has_random_effects(dm)
    if method isa MLE || method isa MAP
        has_re &&
            error("MLE/MAP identifiability diagnostics require models without random effects. Use method=:laplace for random-effects models.")
    elseif method isa Union{Laplace, FOCEI}
        has_re ||
            error("Laplace/FOCEI identifiability diagnostics require random effects. Use method=:mle or :map for fixed-effects models.")
    else
        error("Unsupported method $(typeof(method)) for identifiability diagnostics.")
    end

    fe = get_fixed(get_model(dm))
    fixed_names = get_names(fe)
    isempty(fixed_names) &&
        error("identifiability_report requires at least one fixed effect.")

    if method isa MAP
        priors = get_priors(fe)
        has_prior = !isempty(keys(priors)) &&
            any(!(getfield(priors, k) isa Priorless) for k in keys(priors))
        has_prior ||
            error("MAP identifiability diagnostics require at least one prior on fixed effects.")
    end
    return nothing
end

function _select_point(
        fe::FixedEffects, at,
        fit_point::Union{Nothing, ComponentArray} = nothing
    )
    if at isa ComponentArray
        return at, :custom
    elseif at === :start
        return get_θ0_untransformed(fe), :start
    elseif at === :fit
        fit_point === nothing && error("at=:fit requires a fitted parameter vector.")
        return fit_point, :fit
    elseif at isa Symbol
        error("Unsupported at=$(at). Use :start, :fit, or a ComponentArray.")
    else
        error("Unsupported at argument of type $(typeof(at)). Use :start, :fit, or a ComponentArray.")
    end
end

function _prepare_ident_point(
        fe::FixedEffects, θ_at_u::ComponentArray, constants::NamedTuple
    )
    fixed_names = get_names(fe)
    for n in fixed_names
        hasproperty(θ_at_u, n) ||
            error("Parameter vector at-point is missing fixed effect $(n).")
    end
    fixed_set = Set(fixed_names)
    for n in keys(constants)
        n in fixed_set || error("Unknown constant parameter $(n).")
    end

    free_names = [n for n in fixed_names if !(n in keys(constants))]
    isempty(free_names) &&
        error("identifiability_report requires at least one free fixed effect. Remove constants or keep one parameter free.")

    transform = get_transform(fe)
    inv_transform = get_inverse_transform(fe)

    θ_const_u = deepcopy(θ_at_u)
    _apply_constants!(θ_const_u, constants)
    θ_const_t = transform(θ_const_u)
    θ_free_t = θ_const_t[free_names]

    ranges = Vector{UnitRange{Int}}(undef, length(free_names))
    offset = 1
    for (i, n) in enumerate(free_names)
        v = getproperty(θ_free_t, n)
        len = v isa Number ? 1 : length(vec(v))
        ranges[i] = offset:(offset + len - 1)
        offset += len
    end
    offset - 1 == length(θ_free_t) ||
        error("Internal error while building free-parameter index map.")

    return (;
        free_names = free_names,
        ranges = ranges,
        transform = transform,
        inv_transform = inv_transform,
        θ_const_u = θ_const_u,
        θ_const_t = θ_const_t,
        θ_free_t = θ_free_t,
        axs_free = getaxes(θ_free_t),
        axs_full = getaxes(θ_const_t),
    )
end

function _merge_full_theta(θ_const_t, axs_full, θt_free, free_names)
    T = eltype(θt_free)
    θt_full = ComponentArray(T.(θ_const_t), axs_full)
    for n in free_names
        setproperty!(θt_full, n, getproperty(θt_free, n))
    end
    return θt_full
end

function _laplace_seed(rng::AbstractRNG, rng_seed::Union{Nothing, UInt64})
    return rng_seed === nothing ? rand(rng, UInt64) : rng_seed
end

function _svd_tol(svals::AbstractVector, atol::Real, rtol::Real)
    isempty(svals) && return float(atol)
    return max(float(atol), float(rtol) * maximum(svals))
end

function _condition_number_from_svals(svals::AbstractVector, tol::Real)
    isempty(svals) && return 1.0
    n_nonzero = count(>(tol), svals)
    n_nonzero == 0 && return Inf
    n_nonzero < length(svals) && return Inf
    return svals[1] / svals[end]
end

function _null_loadings(
        v::AbstractVector, free_names::Vector{Symbol}, ranges::Vector{UnitRange{Int}}
    )
    mags = Vector{Float64}(undef, length(free_names))
    total = 0.0
    for i in eachindex(free_names)
        m = norm(view(v, ranges[i]))
        mags[i] = m
        total += m
    end
    if total > 0
        @inbounds for i in eachindex(mags)
            mags[i] /= total
        end
    end
    return NamedTuple{Tuple(free_names)}(Tuple(mags))
end

function _build_null_directions(
        H::AbstractMatrix,
        free_names::Vector{Symbol},
        ranges::Vector{UnitRange{Int}},
        tol::Real,
        d::AbstractVector = ones(size(H, 1))
    )
    size(H, 1) == 0 && return NullDirection[]
    # eigenvectors, so that a negative-curvature direction is reported, not counted as rank
    F = eigen(Symmetric(Matrix{Float64}(H)))
    out = NullDirection[]
    for i in eachindex(F.values)
        F.values[i] > tol && continue
        # back from the scaled coordinates of `H = D^-1/2 Hraw D^-1/2`
        v = Vector{Float64}(F.vectors[:, i] ./ d)
        v ./= norm(v)
        load = _null_loadings(v, free_names, ranges)
        push!(out, NullDirection(abs(Float64(F.values[i])), v, load))
    end
    return out
end

function _hessian_fd_from_grad(
        grad_fun::Function,
        x0::Vector{Float64};
        abs_step::Real,
        rel_step::Real,
        max_tries::Int
    )
    n = length(x0)
    H = zeros(Float64, n, n)
    for j in 1:n
        h = max(float(abs_step), float(rel_step) * abs(x0[j]))
        col = _fd_hessian_column(grad_fun, x0, j, h, max_tries)
        col === nothing &&
            error("Failed to compute finite-difference Hessian column $(j). Try larger fd_abs_step/fd_rel_step or use better starting values.")
        # A step wider than the coordinate's own curvature scale 1/sqrt(H_jj) is not local:
        # shrink it, so the result does not depend on the parameter's units (F10).
        for _ in 1:3
            hjj = col[j]
            (isfinite(hjj) && hjj > 0 && h > 0.1 / sqrt(hjj)) || break
            h = 0.1 / sqrt(hjj)
            col_new = _fd_hessian_column(grad_fun, x0, j, h, max_tries)
            col_new === nothing && break
            col = col_new
        end
        H[:, j] .= col
    end
    return 0.5 .* (H .+ H')
end

function _fd_hessian_column(grad_fun, x0::Vector{Float64}, j::Int, h::Float64, max_tries::Int)
    for _ in 1:max_tries
        xp = copy(x0)
        xm = copy(x0)
        xp[j] += h
        xm[j] -= h
        gp = grad_fun(xp)
        gm = grad_fun(xm)
        all(isfinite, gp) && all(isfinite, gm) && return (gp .- gm) ./ (2h)
        h *= 0.5
    end
    return nothing
end

# Correlation scaling D^-1/2 H D^-1/2 (D = |diag H|): rank and conditioning tests on it do
# not depend on the units of the parameters (F10). Returns the scale vector and the matrix.
function _corr_scale(H::AbstractMatrix)
    d = [isfinite(h) && h != 0 ? sqrt(abs(h)) : 1.0 for h in diag(H)]
    return d, H ./ (d .* d')
end

function _gradient_fd_from_obj(
        obj_fun::Function,
        x0::Vector{Float64};
        abs_step::Real = 1.0e-6,
        rel_step::Real = 1.0e-6,
        max_tries::Int = 8
    )
    n = length(x0)
    g = zeros(Float64, n)
    f0 = obj_fun(x0)
    for j in 1:n
        h = max(float(abs_step), float(rel_step) * abs(x0[j]))
        d = _fd_gradient_entry(obj_fun, x0, f0, j, h, max_tries)
        d === nothing && error("Failed to compute finite-difference gradient entry $(j).")
        # As in _hessian_fd_from_grad: shrink a step wider than the curvature scale (#461).
        for _ in 1:3
            (isfinite(d.d2) && d.d2 > 0 && d.h > 0.1 / sqrt(d.d2)) || break
            d_new = _fd_gradient_entry(obj_fun, x0, f0, j, 0.1 / sqrt(d.d2), max_tries)
            d_new === nothing && break
            d = d_new
        end
        g[j] = d.g
    end
    return g
end

# Central difference along coordinate j, with the second difference d2 for the step check.
function _fd_gradient_entry(obj_fun, x0::Vector{Float64}, f0, j::Int, h::Float64, max_tries::Int)
    for _ in 1:max_tries
        xp = copy(x0)
        xm = copy(x0)
        xp[j] += h
        xm[j] -= h
        fp = obj_fun(xp)
        fm = obj_fun(xm)
        isfinite(fp) && isfinite(fm) &&
            return (; g = (fp - fm) / (2h), d2 = (fp - 2 * f0 + fm) / h^2, h)
        h *= 0.5
    end
    return nothing
end

function _laplace_batch_labels(dm::DataModel, info::REBatchInfo)
    cache = get_laplace_cache(get_re_group_info(dm))
    cache === nothing && return String[]
    labels = String[]
    for (ri, re) in enumerate(get_re_names(cache))
        re_info = get_re_info(info)[ri]
        levels_all = get_re_index(cache)[ri].levels
        for (li, level_id) in enumerate(get_levels(get_re_map(re_info)))
            level = levels_all[level_id]
            r = get_ranges(re_info)[li]
            if get_is_scalar(re_info)
                push!(labels, string(re, "[", level, "]"))
            else
                for k in 1:length(r)
                    push!(labels, string(re, "[", level, "][", k, "]"))
                end
            end
        end
    end
    return labels
end

function _build_re_information(
        dm::DataModel,
        method::Union{Laplace, FOCEI},
        θu::ComponentArray,
        batch_infos::Vector{REBatchInfo},
        const_cache::REConstantsCache,
        ll_cache,
        ebe_cache::_LaplaceCache,
        seed::UInt64;
        atol::Real,
        rtol::Real
    )
    isempty(batch_infos) && return RandomEffectInformation[]
    ebe_serialization = ll_cache isa Vector ? SciMLBase.EnsembleThreads() :
        SciMLBase.EnsembleSerial()
    inner_opts = _resolve_inner_options(method.inner, dm)
    multistart_opts = _resolve_multistart_options(method.multistart, inner_opts)
    bstars = _laplace_get_bstar!(
        ebe_cache, dm, batch_infos, θu, const_cache, ll_cache;
        optimizer = inner_opts.optimizer,
        optim_kwargs = inner_opts.kwargs,
        adtype = inner_opts.adtype,
        grad_tol = inner_opts.grad_tol,
        theta_tol = 0.0,
        multistart = multistart_opts,
        rng = Random.Xoshiro(seed),
        serialization = ebe_serialization
    )
    hmode = _dev_curvature(method)
    out = RandomEffectInformation[]
    hess_opts = method.hessian
    for (bi, info) in enumerate(batch_infos)
        nb = get_n_b(info)
        labels = _laplace_batch_labels(dm, info)
        nb == 0 && begin
            push!(
                out,
                RandomEffectInformation(
                    bi, 0, labels, Float64[], Float64[], 0, 0, float(atol), 1.0, true
                )
            )
            continue
        end
        b = bstars[bi]
        cache_for_h = ll_cache isa Vector ? ll_cache[1] : ll_cache
        _, H, _ = _laplace_logdet_negH(
            dm, info, θu, b, const_cache, cache_for_h, ebe_cache.ad_cache, bi;
            jitter = hess_opts.jitter,
            max_tries = hess_opts.max_tries,
            growth = hess_opts.growth,
            adaptive = hess_opts.adaptive,
            scale_factor = hess_opts.scale_factor,
            ctx = "identifiability_re",
            hmode = hmode,
            hess_cache = nothing,
            use_cache = false
        )
        A = Symmetric(-H)
        svals = svdvals(Matrix(A))
        eigs = eigvals(A)
        tol = _svd_tol(svals, atol, rtol)
        rank = count(>(tol), svals)
        nullity = length(svals) - rank
        cond = _condition_number_from_svals(svals, tol)
        posdef = isempty(eigs) || minimum(eigs) > tol
        push!(
            out,
            RandomEffectInformation(
                bi, nb, labels, Float64.(svals), Float64.(eigs),
                rank, nullity, tol, cond, posdef
            )
        )
    end
    return out
end

function _build_no_re_objective(
        dm::DataModel,
        method::Union{MLE, MAP},
        prep,
        fe::FixedEffects;
        penalty::NamedTuple = NamedTuple(),
        extra_objective = nothing,
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads()
    )
    ll_cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = serialization, force_saveat = true
    )
    has_penalty = !isempty(keys(penalty))
    has_prior = method isa MAP

    function obj_only(x_vec)
        θt_free = x_vec isa ComponentArray ? x_vec : ComponentArray(x_vec, prep.axs_free)
        θt_full = _merge_full_theta(prep.θ_const_t, prep.axs_full, θt_free, prep.free_names)
        θu = prep.inv_transform(θt_full)
        ll = loglikelihood(
            dm, θu, ComponentArray(); cache = ll_cache, serialization = serialization
        )
        ll == -Inf && return Inf
        obj = -ll
        if has_prior
            lp = logprior(fe, θu)
            lp == -Inf && return Inf
            obj += -lp
        end
        if has_penalty
            obj += _penalty_value(θu, penalty)
        end
        extra_objective === nothing || (obj += extra_objective(θu))
        return obj
    end

    grad_fun = function (x)
        xv = Float64.(collect(x))
        try
            return Float64.(ForwardDiff.gradient(obj_only, xv))
        catch err
            err isa InterruptException && rethrow()
            return _gradient_fd_from_obj(obj_only, xv)
        end
    end
    # Per-individual scores of the data term (columns) and the terms outside it, for the
    # information matrix away from a stationary point (#516).
    ll_cache_1 = ll_cache isa AbstractVector ? ll_cache[1] : ll_cache
    score_fun = function (x)
        xv = Float64.(collect(x))
        n_ind = length(get_individuals(dm))
        S = Matrix{Float64}(undef, length(xv), n_ind)
        for i in 1:n_ind
            w = _ind_weight(dm, i)
            if iszero(w)
                S[:, i] .= 0.0
                continue
            end
            f_i = function (z)
                θu = _ident_theta_u(prep, z)
                ll = _loglikelihood_individual(dm, i, θu, ComponentArray(), ll_cache_1)
                return ll == -Inf ? oftype(ll, Inf) : -w * ll
            end
            S[:, i] .= try
                ForwardDiff.gradient(f_i, xv)
            catch err
                err isa InterruptException && rethrow()
                _gradient_fd_from_obj(f_i, xv)
            end
        end
        return S
    end
    nondata_fun = function (x)
        θu = _ident_theta_u(prep, x)
        v = zero(eltype(θu))
        has_prior && (v -= logprior(fe, θu))
        has_penalty && (v += _penalty_value(θu, penalty))
        extra_objective === nothing || (v += extra_objective(θu))
        return v
    end
    objective_symbol = method isa MAP ? :posterior : :likelihood
    return obj_only, grad_fun, objective_symbol, RandomEffectInformation[], score_fun, nondata_fun
end

function _ident_theta_u(prep, x)
    θt_free = ComponentArray(x, prep.axs_free)
    θt_full = _merge_full_theta(prep.θ_const_t, prep.axs_full, θt_free, prep.free_names)
    return prep.inv_transform(θt_full)
end

function _build_laplace_objective(
        dm::DataModel,
        method::Union{Laplace, FOCEI},
        prep,
        fe::FixedEffects;
        constants_re::NamedTuple = NamedTuple(),
        penalty::NamedTuple = NamedTuple(),
        extra_objective = nothing,
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(),
        rng_seed::Union{Nothing, UInt64} = nothing,
        atol::Real = 1.0e-8,
        rtol::Real = sqrt(eps(Float64))
    )
    _, batch_infos, const_cache = _build_re_chart_batch_infos(dm, constants_re; logs = true)
    ll_cache = _with_foce(
        build_ll_cache(
            dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
            serialization = serialization, force_saveat = true
        ), _foce_of(_dev_curvature(method))
    )
    seed = _laplace_seed(rng, rng_seed)
    ebe_cache = _init_laplace_eval_cache(length(batch_infos), Float64)
    cache_opts = LaplaceCacheOptions(0.0)
    inner_opts = _resolve_inner_options(method.inner, dm)
    multistart_opts = _resolve_multistart_options(method.multistart, inner_opts)
    has_penalty = !isempty(keys(penalty))
    hmode = _dev_curvature(method)

    function eval_obj_grad(x_vec::Vector{Float64})
        θt_free = ComponentArray(x_vec, prep.axs_free)
        θt_full = _merge_full_theta(prep.θ_const_t, prep.axs_full, θt_free, prep.free_names)
        θu = prep.inv_transform(θt_full)

        obj, grad_u, _ = _laplace_objective_and_grad(
            dm, batch_infos, θu, const_cache, ll_cache, ebe_cache;
            inner = inner_opts,
            hessian = method.hessian,
            cache_opts = cache_opts,
            multistart = multistart_opts,
            rng = Random.Xoshiro(seed),
            serialization = serialization,
            hmode = hmode
        )
        obj == Inf && return (Inf, fill(NaN, length(x_vec)), θu)

        if has_penalty
            obj += _penalty_value(θu, penalty)
            pen_grad = ForwardDiff.gradient(v -> _penalty_value(v, penalty), θu)
            grad_u = grad_u .+ pen_grad
        end
        if extra_objective !== nothing
            obj += extra_objective(θu)
            grad_u = grad_u .+ ForwardDiff.gradient(extra_objective, θu)
        end

        grad_t = apply_inv_jacobian_T(prep.inv_transform, θt_full, grad_u)
        grad_free = similar(θt_free)
        for n in prep.free_names
            setproperty!(grad_free, n, getproperty(grad_t, n))
        end
        return (Float64(obj), Float64.(collect(grad_free)), θu)
    end

    obj_only = x -> eval_obj_grad(x)[1]
    grad_fun = x -> eval_obj_grad(x)[2]
    # Per-batch marginal scores (columns), each batch solved on its own as in the Wald
    # sandwich, and the penalty/extra_objective terms (#516).
    score_fun = function (x)
        xv = Float64.(collect(x))
        θu = _ident_theta_u(prep, xv)
        θt_full = _merge_full_theta(prep.θ_const_t, prep.axs_full, ComponentArray(xv, prep.axs_free), prep.free_names)
        S = Matrix{Float64}(undef, length(xv), length(batch_infos))
        for (bi, info) in enumerate(batch_infos)
            obj_b, grad_u, _ = _laplace_objective_and_grad(
                dm, REBatchInfo[info], θu, const_cache, ll_cache, _init_laplace_eval_cache(1, Float64);
                inner = inner_opts,
                hessian = method.hessian,
                cache_opts = cache_opts,
                multistart = multistart_opts,
                rng = Random.Xoshiro(seed + UInt64(bi)),
                serialization = serialization,
                hmode = hmode
            )
            if !isfinite(obj_b)
                S[:, bi] .= NaN
                continue
            end
            grad_t = apply_inv_jacobian_T(prep.inv_transform, θt_full, grad_u)
            for (n, r) in zip(prep.free_names, prep.ranges)
                g_n = getproperty(grad_t, n)
                S[r, bi] .= g_n isa Number ? g_n : vec(collect(g_n))
            end
        end
        return S
    end
    nondata_fun = function (x)
        θu = _ident_theta_u(prep, x)
        v = zero(eltype(θu))
        has_penalty && (v += _penalty_value(θu, penalty))
        extra_objective === nothing || (v += extra_objective(θu))
        return v
    end
    objective_symbol = :laplace_likelihood
    re_info_fun = x -> begin
        θt_free = ComponentArray(x, prep.axs_free)
        θt_full = _merge_full_theta(prep.θ_const_t, prep.axs_full, θt_free, prep.free_names)
        θu = prep.inv_transform(θt_full)
        _build_re_information(
            dm, method, θu, batch_infos, const_cache, ll_cache,
            ebe_cache, seed; atol = atol, rtol = rtol
        )
    end
    return obj_only, grad_fun, objective_symbol, re_info_fun, score_fun, nondata_fun
end

function _compute_hessian(
        obj_only::Function,
        grad_fun::Function,
        x0::Vector{Float64};
        backend::Symbol,
        abs_step::Real,
        rel_step::Real,
        max_tries::Int
    )
    if backend == :forwarddiff
        H = ForwardDiff.hessian(obj_only, x0)
        return 0.5 .* (Float64.(H) .+ Float64.(H'))
    elseif backend == :fd_gradient
        return _hessian_fd_from_grad(
            grad_fun, x0; abs_step = abs_step, rel_step = rel_step, max_tries = max_tries
        )
    end
    error("Unknown hessian_backend $(backend). Use :auto, :forwarddiff, or :fd_gradient.")
end

# A point counts as stationary when no coordinate's Newton step exceeds this many standard
# errors (#516).
const _IDENT_STATIONARY_TOL = 0.1

# Largest |g_j| / sqrt(|H_jj|), the Newton step of coordinate j in standard-error units
# when correlations are ignored. Inf for a non-finite gradient.
function _ident_scaled_gradient(g::AbstractVector, H::AbstractMatrix)
    isempty(g) && return 0.0
    all(isfinite, g) || return Inf
    d = abs.(diag(H))
    floor = 1.0e-8 * max(maximum(x -> isfinite(x) ? x : 0.0, d), eps())
    return maximum(abs.(g) ./ sqrt.(max.(d, floor)))
end

# The matrix the verdict is based on: the Hessian at a stationary point; otherwise the
# score outer product plus the Hessian of the non-data terms, which is a valid information
# matrix at any point. With fewer informative units than free coordinates the outer
# product cannot have full rank, so the Hessian is kept and only its positive eigenvalues
# count.
function _ident_information(H, x0, stationary::Bool, scaled_grad, score_fun, nondata_fun, rtol::Real)
    stationary && return H, :hessian
    p = length(x0)
    S = score_fun === nothing ? nothing : score_fun(x0)
    Hn = nondata_fun === nothing ? zeros(p, p) : try
            Float64.(ForwardDiff.hessian(nondata_fun, x0))
    catch
            fill(NaN, p, p)
    end
    finite = S !== nothing && all(isfinite, S) && all(isfinite, Hn)
    n_units = finite ? _ident_score_units(S, H, rtol) : 0
    usable = finite && n_units >= p
    head = "identifiability_report: the evaluation point is not a stationary point of the objective (largest gradient entry $(round(scaled_grad; sigdigits = 3)) standard errors), so its Hessian does not measure information there."
    if !usable
        @warn head * " The score outer product is not available ($(S === nothing ? "no scores" : !finite ? "non-finite scores" : "$(n_units) informative individual(s) or batch(es) for $(p) free coordinate(s)")), so the verdict uses the Hessian and counts only its positive eigenvalues. Evaluate at a fitted optimum (at = :fit) for a reliable verdict."
        return H, :hessian
    end
    @warn head * " The verdict uses the outer product of the per-individual scores (per batch for Laplace/FOCEI) instead. Evaluate at a fitted optimum (at = :fit) for the Hessian-based verdict."
    M = S * S' .+ Hn
    return 0.5 .* (M .+ M'), :score_outer_product
end

# Units (score columns) that can add rank: a zero- or tiny-weight unit gives a negligible
# column (#571). Rows scaled by the Hessian diagonal, which does not depend on the columns
# judged, so that parameters in different units count alike; the squared threshold
# matches the rank tolerance `rtol`.
function _ident_score_units(S::AbstractMatrix, H::AbstractMatrix, rtol::Real)
    d = abs.(diag(H))
    floor = 1.0e-8 * max(maximum(x -> isfinite(x) ? x : 0.0, d; init = 0.0), eps())
    c = vec(sqrt.(sum(abs2, S ./ sqrt.(max.(d, floor)); dims = 1)))
    isempty(c) && return 0
    return count(>(sqrt(rtol) * maximum(c)), c)
end

# Option checks with the fit-time validators; invalid input is an ArgumentError (#507).
function _validate_ident_options(dm, fe, at, constants, penalty, fd_abs_step, fd_rel_step, fd_max_tries)
    for (name, v) in (("fd_abs_step", fd_abs_step), ("fd_rel_step", fd_rel_step))
        (isfinite(v) && v > 0) || throw(
            ArgumentError("identifiability_report: $(name) must be finite and > 0. Got $(v).")
        )
    end
    fd_max_tries >= 1 || throw(
        ArgumentError("identifiability_report: fd_max_tries must be >= 1. Got $(fd_max_tries).")
    )
    _rethrow_as_argerror("identifiability_report") do
        _validate_constants_penalty(fe, constants, penalty)
        at isa ComponentArray || return nothing
        θ0 = get_θ0_untransformed(fe)
        for n in get_names(fe)
            hasproperty(at, n) || error("at is missing fixed effect $(n).")
            ref, v = getproperty(θ0, n), getproperty(at, n)
            ok = ref isa Number ? v isa Real : (v isa AbstractArray && length(v) == length(ref))
            ok || error(
                "at.$(n) must match the declared parameter: expected " *
                    (ref isa Number ? "a real number" : "$(length(ref)) values (size $(size(ref)))") *
                    ", got $(repr(v))."
            )
        end
        _validate_theta_override(dm, at, "at"; check_bounds = false)
    end
    return nothing
end

function _identifiability_report(
        dm::DataModel,
        method,
        at,
        fit_point::Union{Nothing, ComponentArray};
        constants::NamedTuple = NamedTuple(),
        constants_re::NamedTuple = NamedTuple(),
        penalty::NamedTuple = NamedTuple(),
        extra_objective = nothing,
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(),
        rng_seed::Union{Nothing, UInt64} = nothing,
        atol::Real = 1.0e-8,
        rtol::Real = sqrt(eps(Float64)),
        hessian_backend::Symbol = :auto,
        fd_abs_step::Real = 1.0e-4,
        fd_rel_step::Real = 1.0e-3,
        fd_max_tries::Int = 8
    )
    fe = get_fixed(get_model(dm))
    _validate_ident_options(dm, fe, at, constants, penalty, fd_abs_step, fd_rel_step, fd_max_tries)
    θ_at_u, at_sym = _select_point(fe, at, fit_point)
    prep = _prepare_ident_point(fe, θ_at_u, constants)

    obj_only = nothing
    grad_fun = nothing
    objective_symbol = :likelihood
    re_info = RandomEffectInformation[]
    re_info_fun = x -> RandomEffectInformation[]
    score_fun = nothing
    nondata_fun = nothing
    default_backend = :forwarddiff

    if method isa MLE || method isa MAP
        obj_only, grad_fun, objective_symbol, re_info, score_fun, nondata_fun = _build_no_re_objective(
            dm, method, prep, fe;
            penalty = penalty,
            extra_objective = extra_objective,
            ode_args = ode_args,
            ode_kwargs = ode_kwargs,
            serialization = serialization
        )
        default_backend = :forwarddiff
    else
        obj_only, grad_fun, objective_symbol, re_info_fun, score_fun, nondata_fun = _build_laplace_objective(
            dm, method, prep, fe;
            constants_re = constants_re,
            penalty = penalty,
            extra_objective = extra_objective,
            ode_args = ode_args,
            ode_kwargs = ode_kwargs,
            serialization = serialization,
            rng = rng,
            rng_seed = rng_seed,
            atol = atol,
            rtol = rtol
        )
        default_backend = :fd_gradient
    end

    backend = hessian_backend == :auto ? default_backend : hessian_backend
    x0 = Float64.(collect(prep.θ_free_t))
    backend_used = backend
    H = try
        _compute_hessian(
            obj_only, grad_fun, x0;
            backend = backend,
            abs_step = fd_abs_step,
            rel_step = fd_rel_step,
            max_tries = fd_max_tries
        )
    catch err
        if backend == :forwarddiff
            @warn "ForwardDiff Hessian failed in identifiability_report; falling back to finite-difference Hessian from gradients." error = sprint(
                showerror, err
            )
            backend_used = :fd_gradient
            _compute_hessian(
                obj_only, grad_fun, x0;
                backend = :fd_gradient,
                abs_step = fd_abs_step,
                rel_step = fd_rel_step,
                max_tries = fd_max_tries
            )
        else
            rethrow(err)
        end
    end

    Hsym = 0.5 .* (H .+ H')
    _, Hs_obj = _corr_scale(Hsym)
    svals_h = svdvals(Hs_obj)
    positive_definite = all(>(_svd_tol(svals_h, atol, rtol)), eigvals(Symmetric(Hs_obj)))

    # Away from a stationary point the Hessian adds a residual-weighted curvature term that
    # can fill a non-identifiable direction (#516); use an information matrix there.
    scaled_grad = _ident_scaled_gradient(grad_fun(x0), Hsym)
    stationary = scaled_grad <= _IDENT_STATIONARY_TOL
    M, information = _ident_information(
        Hsym, x0, stationary, scaled_grad, score_fun, nondata_fun, rtol
    )

    dscale, Hs = _corr_scale(M)
    svals = svdvals(Hs)
    eigs = eigvals(Symmetric(Hs))
    tol = _svd_tol(svals, atol, rtol)
    # a negative eigenvalue is no information
    rank = count(>(tol), eigs)
    nullity = length(eigs) - rank
    cond = nullity > 0 ? Inf : _condition_number_from_svals(svals, tol)
    null_dirs = _build_null_directions(Hs, prep.free_names, prep.ranges, tol, dscale)
    svals_raw = svdvals(Hsym)
    raw_cond = isempty(svals_raw) ? 1.0 : svals_raw[1] / svals_raw[end]
    locally_identifiable = nullity == 0
    if method isa Union{Laplace, FOCEI}
        re_info = re_info_fun(x0)
    end

    settings = (;
        atol = float(atol),
        rtol = float(rtol),
        hessian_backend = backend_used,
        fd_abs_step = float(fd_abs_step),
        fd_rel_step = float(fd_rel_step),
        fd_max_tries = fd_max_tries,
        serialization = serialization,
        raw_condition_number = Float64(raw_cond),
        information = information,
        stationary = stationary,
        scaled_gradient = Float64(scaled_grad),
    )

    return IdentifiabilityReport(
        _ident_method_symbol(method),
        objective_symbol,
        at_sym,
        prep.θ_const_u,
        prep.θ_const_t,
        prep.free_names,
        Matrix{Float64}(Hsym),
        Float64.(svals),
        Float64.(eigs),
        rank,
        nullity,
        tol,
        cond,
        locally_identifiable,
        positive_definite,
        null_dirs,
        re_info,
        settings
    )
end

"""
    identifiability_report(dm::DataModel; method, at, constants, constants_re, penalty,
                           ode_args, ode_kwargs, serialization, rng, rng_seed, atol, rtol,
                           hessian_backend, fd_abs_step, fd_rel_step, fd_max_tries)
                           -> IdentifiabilityReport

    identifiability_report(res::FitResult; method, at, constants, constants_re, penalty,
                           ode_args, ode_kwargs, serialization, rng, rng_seed, atol, rtol,
                           hessian_backend, fd_abs_step, fd_rel_step, fd_max_tries)
                           -> IdentifiabilityReport

Compute a local identifiability report by evaluating the Hessian of the chosen objective
at a specified parameter point and checking its rank.

When called with a `DataModel`, the starting values from the model definition are used by
default (`at=:start`). When called with a `FitResult`, the fitted parameter estimates are
used by default (`at=:fit`).

The Hessian measures information only at a stationary point of the objective. When some
gradient entry exceeds 0.1 standard errors (`|g_j| / sqrt(|H_jj|)`), as at the default
`at = :start`, a warning is emitted and the verdict uses the sum of the outer products of
the per-individual scores (per-batch marginal scores for `Laplace`/`FOCEI`) plus the
Hessian of the prior, `penalty` and `extra_objective` terms. This information matrix is
valid at any point, and a structurally non-identifiable direction is in its null space.
With fewer individuals (batches) than free coordinates it cannot have full rank, so the
Hessian is kept and the warning says so. Only informative units count here: a unit counts
when the norm of its score, with each coordinate divided by the square root of the
corresponding Hessian diagonal entry, exceeds `sqrt(rtol)` times the largest such norm
(about `1.2e-4` at the default `rtol`), so a unit with zero or negligible weight does not
count. In both cases only eigenvalues above the tolerance count towards the rank, so a
negative-curvature direction is reported as a null direction, and `positive_definite`
tells whether the Hessian is positive definite, also at a non-stationary point.

Invalid `constants`, `penalty`, `at` or finite-difference options raise an
`ArgumentError`.

# Keyword Arguments
- `method::Union{Symbol, FittingMethod} = :auto`: estimation method whose objective is
  used. `:auto` selects `MLE` for models without random effects and `FOCEI` otherwise
  (`Laplace` when an outcome distribution has no closed-form Fisher information).
  Supported symbols: `:mle`, `:map`, `:laplace`, `:focei`. `FOCEI` uses its
  Fisher-information inner curvature, as in its fit.
- `at::Union{Symbol, ComponentArray} = :start`: evaluation point. `:start` uses the
  model initial values, `:fit` uses the fitted estimates (only for the `FitResult`
  method), or a `ComponentArray` of untransformed parameter values.
- `constants`, `constants_re`, `penalty`, `ode_args`, `ode_kwargs`, `serialization`, `rng`:
  forwarded to the objective; see [`fit_model`](@ref) for descriptions.
- `rng_seed::Union{Nothing, UInt64} = nothing`: optional fixed seed for reproducibility.
- `atol::Real = 1e-8`: absolute tolerance for Hessian rank determination.
- `rtol::Real = sqrt(eps(Float64))`: relative tolerance for Hessian rank determination.
- `hessian_backend::Symbol = :auto`: Hessian computation backend. `:auto` uses ForwardDiff
  for `MLE`/`MAP` (falling back to finite differences of the gradient if it fails) and finite
  differences of the exact marginal gradient, with the modes re-solved, for `Laplace`/`FOCEI`.
  `:forwarddiff` with `Laplace`/`FOCEI` is an `ArgumentError`: AD of that objective holds the
  modes fixed.
- `fd_abs_step::Real = 1e-4`: absolute finite-difference step size.
- `fd_rel_step::Real = 1e-3`: relative finite-difference step size.
- `fd_max_tries::Int = 8`: maximum step-size retry attempts for finite differences.

# Returns
An [`IdentifiabilityReport`](@ref) with the Hessian, its spectral decomposition, a
local identifiability verdict, and any null directions.
"""
function identifiability_report(
        dm::DataModel;
        method::Union{Symbol, AbstractString, FittingMethod, _MethodChain} = :auto,
        at::Union{Symbol, AbstractString, ComponentArray} = :start,
        constants::Union{NamedTuple, AbstractDict} = NamedTuple(),
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        penalty::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args::Tuple = (),
        ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(),
        rng_seed::Union{Nothing, UInt64} = nothing,
        atol::Real = 1.0e-8,
        rtol::Real = sqrt(eps(Float64)),
        hessian_backend::Union{Symbol, AbstractString} = :auto,
        fd_abs_step::Real = 1.0e-4,
        fd_rel_step::Real = 1.0e-3,
        fd_max_tries::Int = 8
    )
    constants = _as_namedtuple(constants)
    constants_re = _as_namedtuple(constants_re)
    penalty = _as_namedtuple(penalty)
    ode_kwargs = _as_namedtuple(ode_kwargs)
    at = _as_symbol(at)
    hessian_backend = _as_symbol(hessian_backend)
    method_use = _resolve_ident_method(dm, method; ode_args = ode_args, ode_kwargs = ode_kwargs)
    _validate_ident_method(dm, method_use, hessian_backend)
    return _identifiability_report(
        dm,
        method_use,
        at,
        nothing;
        constants = constants,
        constants_re = constants_re,
        penalty = penalty,
        ode_args = ode_args,
        ode_kwargs = ode_kwargs,
        serialization = serialization,
        rng = rng,
        rng_seed = rng_seed,
        atol = atol,
        rtol = rtol,
        hessian_backend = hessian_backend,
        fd_abs_step = fd_abs_step,
        fd_rel_step = fd_rel_step,
        fd_max_tries = fd_max_tries
    )
end

function identifiability_report(
        res::FitResult;
        method::Union{Symbol, AbstractString, FittingMethod, _MethodChain} = :fit,
        at::Union{Symbol, AbstractString, ComponentArray} = :fit,
        constants::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        constants_re::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        penalty::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        ode_args::Union{Nothing, Tuple} = nothing,
        ode_kwargs::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        serialization::Union{Nothing, SciMLBase.EnsembleAlgorithm} = nothing,
        rng::Union{Nothing, AbstractRNG} = nothing,
        rng_seed::Union{Nothing, UInt64} = nothing,
        atol::Real = 1.0e-8,
        rtol::Real = sqrt(eps(Float64)),
        hessian_backend::Union{Symbol, AbstractString} = :auto,
        fd_abs_step::Real = 1.0e-4,
        fd_rel_step::Real = 1.0e-3,
        fd_max_tries::Int = 8
    )
    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; call identifiability_report(dm, ...) instead.")

    constants = _as_namedtuple(constants)
    constants_re = _as_namedtuple(constants_re)
    penalty = _as_namedtuple(penalty)
    ode_kwargs = _as_namedtuple(ode_kwargs)
    method = _as_symbol(method)
    at = _as_symbol(at)
    hessian_backend = _as_symbol(hessian_backend)
    method_use = if method === :fit
        m_fit = get_method(res)
        if m_fit isa Union{MLE, MAP, Laplace, FOCEI}
            m_fit
        elseif m_fit isa _SavedFittingMethod && m_fit.kind === :mle
            MLE()  # no MLE option changes the objective
        elseif m_fit isa _SavedFittingMethod
            @warn "$(uppercase(string(m_fit.kind))) fit restored with load_fit: original method options are not saved; using method=:auto."
            :auto
        else
            @warn "identifiability_report does not have a direct objective for $(typeof(get_method(res))); using method=:auto."
            :auto
        end
    else
        method
    end
    fitkw = get_fit_kwargs(res)
    constants_use = constants === nothing ?
        (
            haskey(fitkw, :constants) ? getfield(fitkw, :constants) :
            NamedTuple()
        ) : constants
    constants_re_use = constants_re === nothing ?
        (
            haskey(fitkw, :constants_re) ? getfield(fitkw, :constants_re) :
            NamedTuple()
        ) : constants_re
    penalty_use = penalty === nothing ?
        (haskey(fitkw, :penalty) ? getfield(fitkw, :penalty) : NamedTuple()) :
        penalty
    ode_args_use = ode_args === nothing ?
        (haskey(fitkw, :ode_args) ? getfield(fitkw, :ode_args) : ()) : ode_args
    ode_kwargs_use = ode_kwargs === nothing ?
        (
            haskey(fitkw, :ode_kwargs) ? getfield(fitkw, :ode_kwargs) :
            NamedTuple()
        ) : ode_kwargs
    serialization_use = serialization === nothing ?
        (
            haskey(fitkw, :serialization) ? getfield(fitkw, :serialization) :
            EnsembleThreads()
        ) : serialization
    rng_use = rng === nothing ? _fit_rng_copy(res, _default_rng()) : rng
    method_use = _resolve_ident_method(
        dm, method_use; ode_args = ode_args_use, ode_kwargs = ode_kwargs_use
    )
    _validate_ident_method(dm, method_use, hessian_backend)

    fit_point = get_params(res; scale = :untransformed)

    return _identifiability_report(
        dm,
        method_use,
        at,
        fit_point;
        constants = constants_use,
        constants_re = constants_re_use,
        penalty = penalty_use,
        extra_objective = _fit_kw(res, :extra_objective, nothing),
        ode_args = ode_args_use,
        ode_kwargs = ode_kwargs_use,
        serialization = serialization_use,
        rng = rng_use,
        rng_seed = rng_seed,
        atol = atol,
        rtol = rtol,
        hessian_backend = hessian_backend,
        fd_abs_step = fd_abs_step,
        fd_rel_step = fd_rel_step,
        fd_max_tries = fd_max_tries
    )
end
