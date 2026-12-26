# `penalty = (; w = :auto)`: the quadratic penalty λ/2 Σ w² on the weights of a network, soft tree or
# spline with λ estimated from the same data. Fits at fixed λ alternate with the update
#     λ = (edf + 1) / (Σ w² + 1),   edf = Σ_j (1 - λ (H₊ + Λ)⁻¹_jj),
# where edf is the effective number of weights and H₊ the Hessian of -log L in the weights without
# its negative eigenvalues (Fellner and Schall). The 1s are a weak prior on λ (χ² with one degree of
# freedom), as if one more weight of size 1 had been seen: without them λ grows without bound and
# the network ends at 0 when its effect is weak. With H₊ held fixed, a fixed point is stationary for
#     V = -log L + λ/2 Σ w² + log_volume,
#     log_volume = ½ log det(H₊ + Λ) - ½ Σ log λ + ½ (λ - log λ),
# the approximate evidence (weights w ~ N(0, 1/λ) integrated out), which also compares fits with
# different λ. Each group of weights has its own λ, see `_penalty_groups`.

const _AUTO_PENALTY_ROUNDS = 10
const _AUTO_PENALTY_KWARGS = (
    :constants, :constants_re, :extra_objective, :ode_args, :ode_kwargs, :serialization, :rng, :theta_0_untransformed,
)

_auto_penalty_names(pen::NamedTuple, how::Symbol = :auto) =
    Tuple(k for (k, v) in Base.pairs(pen) if v isa Union{Symbol, AbstractString} && _as_symbol(v) === how)
_auto_penalty_names(pen::AbstractDict, how::Symbol = :auto) = _auto_penalty_names(_as_namedtuple(pen), how)
_auto_penalty_names(::Any, how::Symbol = :auto) = ()

# Positions, within its block, of the weights that share one λ: a layer of a built-in network, the splits
# or the leaves of a soft tree. With one λ for all, the result would depend on the units of the outcome.
# shortcut: one λ for a whole Lux or SimpleChains network, whose layers are not known here; split it there too.
_penalty_groups(p) = [1:length(p.value)]
function _penalty_groups(p::NNParameters)
    p.chain isa FFNN || return [1:length(p.value)]
    s = p.chain.sizes
    ends = cumsum((s[1:(end - 1)] .+ 1) .* s[2:end])
    return [(a + 1):b for (a, b) in zip([0; ends], ends)]
end
function _penalty_groups(p::SoftTreeParameters)
    n = length(p.value)
    splits = n - 2^p.depth * p.n_output
    return [1:splits, (splits + 1):n]
end

# The method whose likelihood sets λ. With the default reltol of 1e-12 its last 100 to 1000 iterations
# change the objective by less than 0.1.
_auto_penalty_method(m::Union{Laplace, FOCEI}) = get(m.optim_kwargs, :reltol, 0.0) == 1.0e-12 ?
    _with_fields(m, (; optim_kwargs = merge(m.optim_kwargs, (; reltol = 1.0e-6)))) : m
_auto_penalty_method(::Union{SAEM, MCEM, VEM, GHQuadrature}) = _auto_penalty_method(Laplace())
_auto_penalty_method(chain::Tuple) = last(map(_auto_penalty_method, chain))   # one λ for all stages
_auto_penalty_method(m) = throw(
    ArgumentError("penalty = :auto and :cv are available for Laplace, FOCEI, SAEM, MCEM, VEM and GHQuadrature, not for $(nameof(typeof(m))). Pass a number.")
)

function _check_auto_penalty(dm::DataModel, names)
    params = get_params(get_fixed(get_model(dm)))
    for n in names
        haskey(params, n) || error("Unknown penalty parameter $(n).")
        params[n] isa Union{NNParameters, SoftTreeParameters, SplineParameters} ||
            throw(ArgumentError("penalty.$(n) = :auto and :cv are for the weights of a network, a soft tree or a spline. Pass a number."))
    end
    return nothing
end

@once function _fit_auto_penalty(
        dm::DataModel, method, args...; penalty, store_data_model::Bool = true, pooled_init = false,
        fit_options_pooled_init = NamedTuple(), _ad_hint::Bool = true, kwargs...
    )
    kw = _drop_constant_penalties(_normalize_fit_options(merge(NamedTuple(kwargs), (; penalty))))
    names = _auto_penalty_names(kw.penalty)
    first_kw = (; pooled_init, fit_options_pooled_init, _ad_hint)
    isempty(names) && return fit_model(dm, method, args...; store_data_model, first_kw..., kw...)
    _check_auto_penalty(dm, names)
    inner = _auto_penalty_method(method)
    same = method isa Union{Laplace, FOCEI}     # the best round is the fit
    θ0 = get_θ0_untransformed(get_fixed(get_model(dm)))
    haskey(kw, :theta_0_untransformed) && (θ0 = _coerce_theta_0(dm, kw.theta_0_untransformed))
    params = get_params(get_fixed(get_model(dm)))
    groups = [_penalty_groups(params[n]) for n in names]
    pos = [_flat_positions(θ0, (n,))[g] for (n, gs) in zip(names, groups) for g in gs]
    ends = cumsum(length.(groups))
    by_block(v) = NamedTuple{names}(Tuple(v[(e - length(gs) + 1):e] for (gs, e) in zip(groups, ends)))
    hess = _weight_hessian(dm, inner, reduce(vcat, pos), kw)
    # λ/2 for every weight
    pen(λ) = (; penalty = merge(kw.penalty, map(v -> reduce(vcat, v), by_block(fill.(λ ./ 2, length.(pos))))))
    loop_kw = same ? kw : NamedTuple(k => v for (k, v) in Base.pairs(kw) if k in _AUTO_PENALTY_KWARGS)

    θ, λ, best, last_V, n_fits = θ0, ones(length(pos)), nothing, Inf, 0
    for _ in 1:_AUTO_PENALTY_ROUNDS
        res = fit_model(
            dm, inner, (same ? args : ())...; loop_kw..., (n_fits == 0 ? first_kw : (; _ad_hint = false))...,
            pen(λ)..., theta_0_untransformed = θ, store_data_model
        )
        n_fits += 1
        θ̂ = get_params(res; scale = :untransformed)
        ok = isfinite(get_objective(res))
        new, edf, log_volume = _penalty_update(ok ? hess(θ̂) : nothing, collect(θ̂), pos, λ)
        V = ok ? get_objective(res) + log_volume : Inf
        (best === nothing || V <= best.V) && (best = (; res, θ = θ̂, λ, edf, log_volume, V))
        if sum(edf) < 2 && n_fits < 4
            # An outcome much larger than 1 also leaves an almost constant network at λ = 1: start again below it.
            new, last_V = λ ./ 100, Inf
        else
            (last_V - V < 0.5 || maximum(abs, log.(new ./ λ)) < 0.1) && break
            last_V = V
        end
        # No fit finds the way back from weights that a far too large λ has pulled to 0.
        θ = minimum(new ./ λ) < 0.1 ? θ0 : θ̂
        λ = new
    end

    res = same ? best.res :
        fit_model(dm, method, args...; store_data_model, _ad_hint = false, kw..., pen(best.λ)..., theta_0_untransformed = best.θ)
    edf = map(sum, by_block(best.edf))
    few = [n for n in names if edf[n] < 2]
    isempty(few) || @warn "penalty = :auto leaves fewer than 2 effective weights in $(join(string.(few), ", ")): the network is almost constant. Either it has no effect, or the outcome is far from size 1. In the second case divide the outcome by its standard deviation and fit again."
    many = [n for n in names if edf[n] > length(get_individuals(dm))]
    isempty(many) || @warn "penalty = :auto leaves more effective weights than individuals in $(join(string.(many), ", ")). If the random effects are too simple, such a network learns the individuals and predicts new ones badly. Use :cv, or compare with the model without the network (`fit_cv`)."
    r = get_result(res)
    auto_penalty = (; lambda = by_block(best.λ), edf, best.log_volume, n_fits = n_fits + !same)
    return _with_fields(res, (; result = _with_result(r; notes = merge(r.notes, (; auto_penalty)))))
end

# `penalty = (; w = :cv)`: the λ of `:auto` or a multiple of it that predicts left-out individuals clearly better.
# `:auto` trusts the rest of the model: with too simple random effects its λ is far too small.
const _CV_PENALTY_FACTORS = (1.0, 0.1, 10.0, 100.0)
@once function _fit_cv_penalty(dm::DataModel, method, args...; penalty, store_data_model::Bool = true, kwargs...)
    kw = _drop_constant_penalties(_normalize_fit_options(merge(NamedTuple(kwargs), (; penalty))))
    names = _auto_penalty_names(kw.penalty, :cv)
    isempty(names) && return fit_model(dm, method, args...; store_data_model, kw...)
    folds = cross_validate(dm, 5)       # first, because it can refuse
    inner = _auto_penalty_method(method)
    same = method isa Union{Laplace, FOCEI}
    fold_kw = same ? kw : NamedTuple(k => v for (k, v) in Base.pairs(kw) if k in _AUTO_PENALTY_KWARGS)
    with(p) = (; penalty = merge(kw.penalty, p))
    fit(p) = fit_model(dm, inner, (same ? args : ())...; store_data_model, fold_kw..., with(p)...)
    auto = fit(NamedTuple{names}(map(_ -> :auto, names)))
    pen(f) = map(v -> f .* v, NamedTuple{names}(get_fit_kwargs(auto).penalty))
    scores = map(_CV_PENALTY_FACTORS) do f
        # the same random draws for every factor
        cv = fit_cv(
            folds, inner, (same ? args : ())...; fold_kw..., with(pen(f))..., rng = copy(get(kw, :rng, _default_rng())),
            unseen_re_mode = :montecarlo, n_mc_samples = 500, fold_serialization = get(kw, :serialization, EnsembleThreads())
        )
        weight(g) = hasproperty(g, :weight) ? g.weight : 1
        Dict(first(g.individual) => sum(g.loglikelihood .* weight(g)) for g in groupby(get_obs_scores(cv), :individual))
    end
    scores = _align_scores(scores)
    factor = _CV_PENALTY_FACTORS[_cv_winner(scores)]
    res = factor == 1 ? auto : fit(pen(factor))
    same || (
        res = fit_model(
            dm, method, args...; store_data_model, kw..., with(pen(factor))...,
            theta_0_untransformed = get_params(res; scale = :untransformed)
        )
    )
    r = get_result(res)
    lambda = map(l -> factor .* l, get_notes(auto).auto_penalty.lambda)
    cv_penalty = (; lambda, factor, factors = _CV_PENALTY_FACTORS, scores = map(sum, scores))
    return _with_fields(res, (; result = _with_result(r; notes = merge(r.notes, (; cv_penalty)))))
end

# The scores of every factor in one order of the individuals. An individual whose solves all fail has no score: -Inf.
function _align_scores(scores)
    ids = sort!(collect(mapreduce(keys, union, scores)); by = string)
    return map(s -> [get(s, id, -Inf) for id in ids], scores)
end

# Index of the best factor from the scores of the left-out individuals. The scores of few individuals are noisy,
# so another factor than the first must win by more than one standard error.
function _cv_winner(scores)
    total = map(s -> all(isfinite, s) ? sum(s) : -Inf, scores)
    wins(k) = total[1] == -Inf || (d = scores[k] .- scores[1]; mean(d) > std(d) / sqrt(length(d)))
    return argmax([k == 1 || wins(k) ? total[k] : -Inf for k in eachindex(scores)])
end

# Next λ and effective number of weights per block, and the volume term of the evidence.
_penalty_update(::Nothing, θ, pos, λ) = (λ, fill(NaN, length(λ)), Inf)
function _penalty_update(H::Matrix{Float64}, θ::Vector{Float64}, pos, λ)
    E = eigen(Symmetric(H))
    blocks = [fill(l, length(p)) for (l, p) in zip(λ, pos)]
    Λ = reduce(vcat, blocks)
    C = cholesky(Symmetric(E.vectors * Diagonal(max.(E.values, 0.0)) * E.vectors' + Diagonal(Λ)))
    left = 1 .- Λ .* diag(inv(C))
    ends = cumsum(length.(pos))
    edf = [sum(left[(e - length(p) + 1):e]) for (e, p) in zip(ends, pos)]
    new = [(d + 1) / (sum(abs2, θ[p]) + 1) for (d, p) in zip(edf, pos)]
    return new, edf, (logdet(C) - sum(log, Λ) + sum(λ .- log.(λ))) / 2
end

# θ -> Hessian of -log L in the entries `pos` of the natural-scale θ, from differences of the gradient:
# less compilation than the exact Hessian, and less time per call.
function _weight_hessian(dm::DataModel, method::Union{Laplace, FOCEI}, pos::Vector{Int}, kw::NamedTuple)
    _, infos, cc = _build_re_chart_batch_infos(dm, get(kw, :constants_re, NamedTuple()); logs = true)
    hmode = _dev_curvature(method)
    ll_cache = _with_foce(
        build_ll_cache(
            dm; ode_args = get(kw, :ode_args, ()), ode_kwargs = get(kw, :ode_kwargs, NamedTuple()),
            force_saveat = true
        ), _foce_of(hmode)
    )
    inner = _wald_tight_inner(_resolve_inner_options(method.inner, dm))
    multistart = _resolve_multistart_options(method.multistart, inner)
    serialization = EnsembleSerial()
    fe = get_fixed(get_model(dm))
    return function (θ̂)
        θ = symmetrize_psd_parameters(θ̂, fe)
        base, axs = collect(θ), getaxes(θ)
        ebe = _init_laplace_eval_cache(length(infos), Float64)
        function grad(x)
            y = copy(base)
            y[pos] = x
            g = _laplace_objective_and_grad(
                dm, infos, ComponentArray(y, axs), cc, ll_cache, ebe; inner, hessian = method.hessian,
                cache_opts = LaplaceCacheOptions(0.0), multistart, rng = Random.Xoshiro(1), serialization, hmode
            )[2]
            return collect(g)[pos]
        end
        return try
            _hessian_fd_from_grad(grad, base[pos]; abs_step = 1.0e-4, rel_step = 1.0e-3, max_tries = 8)
        catch e
            e isa ErrorException || rethrow()
            @warn "penalty = :auto: no finite Hessian at a fit, so the penalty is not updated there."
            nothing
        end
    end
end

# Turns the penalised objective of a run into V, the only one that compares runs with different λ.
function _auto_log_volume(res::FitResult)
    notes = get_notes(res)
    return notes isa NamedTuple && haskey(notes, :auto_penalty) ? notes.auto_penalty.log_volume : 0.0
end

# Runs of a network without a penalty: the lowest objective often is the run that overfits most.
function _warn_unpenalized_ranking(dm::DataModel, method, kw::NamedTuple)
    _base_method(method) isa Union{MLE, Pooled, Laplace, FOCEI, GHQuadrature, SAEM, MCEM, VEM} || return nothing
    params = get_params(get_fixed(get_model(dm)))
    pen, con = get(kw, :penalty, NamedTuple()), get(kw, :constants, NamedTuple())
    names = [n for (n, p) in Base.pairs(params) if p isa Union{NNParameters, SoftTreeParameters} && !haskey(pen, n) && !haskey(con, n)]
    isempty(names) ||
        @warn "Multistart ranks the runs by their likelihood, but the weights $(join(string.(names), ", ")) have no penalty: the best run is often the one that overfits most. Use penalty = (; $(first(names)) = :auto)."
    return nothing
end
