function _vi_unpack_output(out)
    # Turing >=0.45 returns a `VIResult` struct (fields `q`, `info`, `state`, `ldf`);
    # older versions returned a 3-tuple `(q, info, state)`. Handle both.
    if !(out isa Tuple)
        (hasproperty(out, :q) && hasproperty(out, :info) && hasproperty(out, :state)) ||
            error("Unexpected VI output type $(typeof(out)); expected a VIResult struct or a 3-tuple from Turing.vi.")
        return (getproperty(out, :q), getproperty(out, :info), getproperty(out, :state))
    end
    length(out) == 3 ||
        error("Unexpected VI output tuple length $(length(out)); expected 3.")
    q, b, c = out
    b_is_info = b isa AbstractVector && (isempty(b) || first(b) isa NamedTuple)
    c_is_info = c isa AbstractVector && (isempty(c) || first(c) isa NamedTuple)
    b_is_state = b isa NamedTuple
    c_is_state = c isa NamedTuple
    if b_is_info && c_is_state
        return q, b, c
    elseif c_is_info && b_is_state
        return q, c, b
    elseif b_is_info
        return q, b, c
    elseif c_is_info
        return q, c, b
    end
    error("Could not infer VI output ordering from Turing.vi return values.")
end

function _vi_info_elbos(info)
    isempty(info) && return Float64[]
    out = Vector{Float64}(undef, length(info))
    for i in eachindex(info)
        row = _as_namedtuple(info[i])
        haskey(row, :elbo) || error("VI trace entry $(i) is missing :elbo.")
        out[i] = Float64(getfield(row, :elbo))
    end
    return out
end

function _vi_converged(
        info, max_iter::Int; window::Int = 20, rtol::Float64 = 0.0, atol::Float64 = 1.0e-6,
        q_pass::Bool = true
    )
    isempty(info) && return false
    if length(info) < max_iter
        return true
    end
    elbos = _vi_info_elbos(info)
    all(isfinite, elbos) || return false
    # A short run is still in its transient, where the Monte Carlo SE hides the trend (#495).
    length(elbos) >= 10 * max(window, 4) || return false
    # The ELBO trace is a Monte Carlo estimate: compare the means of the two halves of
    # the last window against their standard error, not single-step differences (#495).
    w = min(max(window, 4), length(elbos))
    w >= 4 || return false
    h = w ÷ 2
    a = @view elbos[(end - w + 1):(end - h)]
    b = @view elbos[(end - h + 1):end]
    se = sqrt(var(a) / length(a) + var(b) / length(b))
    return q_pass && abs(mean(a) - mean(b)) <= 2 * se + atol + rtol * abs(mean(b))
end

# Marginal means and sds of the current variational distribution, from the keywords AdvancedVI
# passes to `callback`; `nothing` for a family without `mean`/`var`.
function _vi_q_snapshot(kw)
    q = haskey(kw, :averaged_params) ? kw[:restructure](kw[:averaged_params]) : get(kw, :q, nothing)
    q === nothing && return nothing
    return try
        vcat(Float64.(mean(q)), sqrt.(Float64.(var(q))))
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
end

# `callback` of `Turing.vi`: keeps the q snapshots of the last `window` iterations, then calls
# the user's callback. Earlier iterations are skipped, so the cost does not grow with max_iter.
struct _VIQRecorder{F}
    snaps::Vector{Vector{Float64}}
    ok::Base.RefValue{Bool}
    first_iter::Int
    window::Int
    user_cb::F
end

function (r::_VIQRecorder)(; kw...)
    if r.ok[] && get(kw, :iteration, r.first_iter) >= r.first_iter
        z = _vi_q_snapshot(kw)
        if z === nothing
            r.ok[] = false
            empty!(r.snaps)
        else
            push!(r.snaps, z)
            length(r.snaps) > r.window && popfirst!(r.snaps)
        end
    end
    return r.user_cb === nothing ? nothing : r.user_cb(; kw...)
end

# The ELBO hardly changes with the scale of q, so the location and scale of q get the same
# half-window test, each coordinate measured in marginal posterior sds of q (#563).
function _vi_q_stationary(snaps, qtol::Float64)
    (isinf(qtol) || isempty(snaps)) && return true, NaN
    d = length(first(snaps)) ÷ 2
    h = length(snaps) ÷ 2
    h >= 2 || return false, NaN
    σ = sum(z -> z[(d + 1):end], @view snaps[(end - h + 1):end]) / h
    all(s -> isfinite(s) && s > 0, σ) || return false, NaN
    σσ = vcat(σ, σ)
    pass, drift, _ = NoLimits._half_window_test([z ./ σσ for z in snaps], qtol, 0.0)
    return pass, Float64(drift)
end

function _vi_coord_names(varinfo, θ0_u::ComponentArray)
    # DynamicPPL >=0.41 removed `syms`, the `varinfo.metadata` layout, and `varinfo[vn]`.
    # Build per-coordinate names from `keys(varinfo)` (the VarNames, in VarInfo order)
    # expanded by each variable's internal (flattened) length — matching the flat order
    # AdvancedVI uses for the variational parameters. Array-valued blocks are spelled
    # with their Cartesian index ("Ω[1,1]"), the coordinate-key convention every chain
    # consumer looks up; `getindex_internal` flattens column-major, as does
    # `CartesianIndices`.
    names = Symbol[]
    for vn in keys(varinfo)
        base = string(vn)
        n = length(DynamicPPL.getindex_internal(varinfo, vn))
        sym = Symbol(base)
        val = hasproperty(θ0_u, sym) ? getproperty(θ0_u, sym) : nothing
        # A length-1 array block still gets an index, as in MCMC chains.
        if n == 1 && !(val isa AbstractArray)
            push!(names, sym)
        elseif val isa AbstractArray && length(val) == n
            for idx in CartesianIndices(val)
                push!(names, Symbol(base, "[", join(Tuple(idx), ","), "]"))
            end
        else
            for i in 1:n
                push!(names, Symbol(base, "[", i, "]"))
            end
        end
    end
    return names
end

# Map variational draws (rows) from the model's unconstrained/linked space — which is what
# `rand(q)` produces under Turing >=0.45 (vi runs with `unconstrained=true`) — back to the
# natural (constrained) parameter space the consumers expect. Requires the stored model;
# after deserialization (model === nothing) the linked draws are returned unchanged.
function NoLimits._vi_unlink_draws(res::VIResult, linked::AbstractMatrix)
    res.model === nothing && return linked
    model = res.model
    vil = DynamicPPL.link(DynamicPPL.VarInfo(model), model)
    ks = collect(keys(vil))
    out = nothing
    for r in axes(linked, 1)
        z = collect(@view linked[r, :])
        vn = DynamicPPL.invlink!!(DynamicPPL.unflatten!!(deepcopy(vil), z), model)
        vals = Float64[]
        for k in ks
            append!(vals, DynamicPPL.getindex_internal(vn, k))
        end
        # The constrained space can be wider than the linked one (a PSD block links to
        # its n(n+1)/2 free coordinates), so size the output from the unlinked row.
        out === nothing && (out = Matrix{Float64}(undef, size(linked, 1), length(vals)))
        out[r, :] .= vals
    end
    return out === nothing ? linked : out
end

# Start `theta_0` in the linked space of `q` (VarInfo order, as `_vi_unlink_draws`), so the
# variational family is centred on the supplied start and Multistart starts differ.
function _vi_linked_location(model, θ0)
    loc = try
        vi0 = DynamicPPL.VarInfo(model)
        z = Float64[]
        for vn in keys(vi0)
            v = getproperty(θ0, Symbol(string(vn)))
            v isa Number ? push!(z, v) : append!(z, vec(v))
        end
        vil = DynamicPPL.link!!(DynamicPPL.unflatten!!(vi0, z), model)
        reduce(vcat, (vec(DynamicPPL.getindex_internal(vil, k)) for k in keys(vil)))
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
    (loc !== nothing && all(isfinite, loc)) && return loc
    @warn "VI could not map theta_0_untransformed into the prior support; using the default initialization."
    return nothing
end

# Start values as the sampled variables: structured Lie blocks by their free coordinates.
function _vi_start_values(fe, free_names, θ0::ComponentArray)
    priors_nt = NoLimits._turing_priors(fe, free_names)
    vals = map(
        n -> NoLimits._mcmc_sampling_value(getfield(priors_nt, n), getproperty(θ0, n)),
        Tuple(free_names)
    )
    return NamedTuple{Tuple(free_names)}(vals)
end

# The DynamicPPL model VI runs on. Its VarInfo layout and the priors' bijectors define the
# linked space of the variational draws, so `_vi_unlink_draws` needs exactly this model.
function _vi_turing_model(
        dm::DataModel, free_names;
        constants::NamedTuple = NamedTuple(), ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        extra_objective = nothing, wrap::Bool = true
    )
    fe = get_fixed(get_model(dm))
    fixed_names = get_names(fe)
    cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = serialization, force_saveat = true
    )
    priors_nt = NoLimits._turing_priors(fe, free_names)
    fname = _build_turing_model(fixed_names, free_names)
    model_fn = Base.invokelatest(getfield, @__MODULE__, fname)
    model = Base.invokelatest(
        model_fn, dm, cache, serialization, priors_nt, constants, extra_objective
    )
    return wrap ? _invokelatest_model(model) : model
end

# Rebuild the VI model of a reloaded fit (`load_fit` drops it) from its DataModel and the
# saved fit keywords, so `sample_posterior` maps the draws back to the natural scale again.
# `extra_objective` is not saved; it only adds log-density terms and does not change the
# linked space.
function NoLimits._vi_rebuild_model(dm::DataModel, fit_kwargs::NamedTuple)
    constants = get(fit_kwargs, :constants, NamedTuple())
    fixed_names = get_names(get_fixed(get_model(dm)))
    free_names = [n for n in fixed_names if !(n in keys(constants))]
    return _vi_turing_model(
        dm, free_names; constants = constants,
        ode_args = get(fit_kwargs, :ode_args, ()),
        ode_kwargs = get(fit_kwargs, :ode_kwargs, NamedTuple()),
        serialization = get(fit_kwargs, :serialization, EnsembleThreads())
    )
end

function NoLimits._vi_fit_impl(
        dm::DataModel, method::VI, args...;
        constants::NamedTuple = NamedTuple(),
        constants_re::NamedTuple = NamedTuple(),
        penalty::NamedTuple = NamedTuple(),
        ode_args::Tuple = (),
        ode_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(),
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        extra_objective = nothing,
        store_data_model::Bool = true
    )
    fit_kwargs = (
        constants = constants,
        constants_re = constants_re,
        penalty = penalty,
        ode_args = ode_args,
        ode_kwargs = ode_kwargs,
        serialization = serialization,
        rng = rng,
        theta_0_untransformed = theta_0_untransformed,
        store_data_model = store_data_model,
        extra_objective = extra_objective,
    )
    re_names = get_re_names(get_random(get_model(dm)))
    if !isempty(re_names)
        error(
            "VI is not supported for models with random effects. " *
                "Use MCMC for full Bayesian inference on mixed-effects models, or " *
                "use Laplace/MCEM/SAEM for likelihood-based mixed-effects estimation."
        )
    end
    isempty(keys(penalty)) ||
        error("VI does not support penalty terms. Use priors and MAP instead.")

    fe = get_fixed(get_model(dm))
    _warn_if_scaled_params(fe; method_name = "VI")
    priors = get_priors(fe)
    fixed_names = get_names(fe)
    fixed_set = Set(fixed_names)
    for name in keys(constants)
        name in fixed_set || error("Unknown constant parameter $(name).")
    end
    free_names = [n for n in fixed_names if !(n in keys(constants))]
    if isempty(free_names)
        error("VI requires at least one sampled parameter. Leave at least one fixed effect free.")
    end
    for name in free_names
        haskey(priors, name) ||
            error("VI requires priors on all free fixed effects. Missing prior for $(name).")
        getfield(priors, name) isa Priorless &&
            error("VI requires priors on all free fixed effects. Priorless for $(name).")
    end
    # The rotation of a block of 3 or more dimensions is restricted by a -Inf wall (#561),
    # which a Gaussian variational family on the linked space cannot represent.
    for pr in values(NoLimits._turing_priors(fe, free_names))
        pr isa NoLimits._StructuredLiePrior &&
            any(>=(3), NoLimits._liepsd_rotation_block_sizes(pr.layout)) &&
            error(
            "VI does not support the structured RealLiePSDMatrix $(pr.name): it has a " *
                "free rotation in a block of 3 or more dimensions, which is sampled on a " *
                "bounded domain that the variational family cannot represent. Use MCMC, " *
                "or blocks of at most 2 dimensions."
        )
    end
    if theta_0_untransformed !== nothing
        for n in fixed_names
            hasproperty(theta_0_untransformed, n) ||
                error("theta_0_untransformed is missing parameter $(n).")
        end
    end

    # `Turing.vi` gets the unwrapped model, called through `invokelatest` once: the
    # wrapper's evaluator infers `Any`, which AdvancedVI's Enzyme rule cannot handle.
    model_raw = _vi_turing_model(
        dm, free_names; constants = constants, ode_args = ode_args,
        ode_kwargs = ode_kwargs, serialization = serialization,
        extra_objective = extra_objective, wrap = false
    )
    model = _invokelatest_model(model_raw)

    max_iter = Int(get(method.turing_kwargs, :max_iter, 1000))
    max_iter >= 1 || error("VI requires max_iter >= 1.")
    family = get(method.turing_kwargs, :family, :meanfield)
    family in (:meanfield, :fullrank) || error("VI family must be :meanfield or :fullrank.")
    q_init = get(method.turing_kwargs, :q_init, nothing)
    adtype = get(method.turing_kwargs, :adtype, Turing.AutoForwardDiff())
    show_progress = Bool(
        get(
            method.turing_kwargs, :show_progress, get(method.turing_kwargs, :progress, false)
        )
    )
    algorithm = get(method.turing_kwargs, :algorithm, nothing)
    conv_window = Int(get(method.turing_kwargs, :convergence_window, 20))
    # Default 0: an ELBO difference is in nats, so a tolerance relative to |ELBO| loosens the test as the data grow (#563).
    conv_rtol = Float64(get(method.turing_kwargs, :convergence_rtol, 0.0))
    conv_atol = Float64(get(method.turing_kwargs, :convergence_atol, 1.0e-6))
    conv_qtol = Float64(get(method.turing_kwargs, :convergence_qtol, 0.05))
    conv_window >= 1 || error("VI convergence_window must be >= 1.")
    conv_qtol > 0 || error("VI convergence_qtol must be > 0 (Inf turns the test of q off).")
    conv_rtol >= 0 || error("VI convergence_rtol must be >= 0.")
    conv_atol >= 0 || error("VI convergence_atol must be >= 0.")

    vi_kwargs = Base.structdiff(
        method.turing_kwargs,
        (
            max_iter = 0,
            family = :meanfield,
            q_init = nothing,
            adtype = nothing,
            progress = false,
            show_progress = false,
            algorithm = nothing,
            convergence_window = 0,
            convergence_rtol = 0.0,
            convergence_atol = 0.0,
            convergence_qtol = 0.0,
            callback = nothing,
        )
    )
    q_window = max(conv_window, 4)
    callback = _VIQRecorder(
        Vector{Vector{Float64}}(), Ref(true), max_iter - q_window + 1, q_window,
        get(method.turing_kwargs, :callback, nothing)
    )
    # Turing >=0.45: `vi(rng, model, family, max_iter)` takes the variational FAMILY as the
    # third argument — a function `(rng, ldf) -> q` (e.g. `q_meanfield_gaussian`). `vi` builds
    # a correctly linked `LogDensityFunction` internally and calls the family on it; the old
    # API of pre-constructing `q` from the model was removed. Pass the family function (a
    # user-supplied `q_init` is honored as-is).
    if q_init === nothing
        q_fam = family == :meanfield ? Turing.q_meanfield_gaussian :
            Turing.q_fullrank_gaussian
        loc = theta_0_untransformed === nothing ? nothing :
            _vi_linked_location(model, _vi_start_values(fe, free_names, theta_0_untransformed))
        q_init = loc === nothing ? q_fam :
            ((r, ldf; kw...) -> q_fam(r, ldf; location = loc, kw...))
    elseif q_init isa Distribution
        throw(
            ArgumentError(
                "VI: `q_init` must be a variational family, a function " *
                    "`(rng, ldf; kwargs...) -> q` such as `Turing.q_meanfield_gaussian` " *
                    "or `Turing.q_fullrank_gaussian`; got a distribution of type " *
                    "$(nameof(typeof(q_init)))."
            )
        )
    elseif theta_0_untransformed !== nothing
        @debug "theta_0_untransformed ignored because turing_kwargs provides q_init."
    end

    # `Turing.vi` also forwards its keywords to the family; keep `callback` away from it.
    q_family = let q_init = q_init
        (r, ldf; callback = nothing, kw...) -> q_init(r, ldf; kw...)
    end
    out = if algorithm === nothing
        Base.invokelatest(
            Turing.vi, rng, model_raw, q_family, max_iter; adtype = adtype,
            show_progress = show_progress, callback = callback, vi_kwargs...
        )
    else
        Base.invokelatest(
            Turing.vi, rng, model_raw, q_family, max_iter; adtype = adtype,
            algorithm = algorithm, show_progress = show_progress, callback = callback,
            vi_kwargs...
        )
    end
    posterior, trace, state = _vi_unpack_output(out)
    n_iter = length(trace)
    elbos = _vi_info_elbos(trace)
    final_elbo = isempty(elbos) ? NaN : elbos[end]
    q_pass, q_drift = _vi_q_stationary(callback.snaps, conv_qtol)
    converged = _vi_converged(
        trace, max_iter; window = conv_window, rtol = conv_rtol, atol = conv_atol,
        q_pass = q_pass
    )

    varinfo = DynamicPPL.VarInfo(model)
    coord_names = _vi_coord_names(varinfo, get_θ0_untransformed(fe))
    obs = get_df(dm)[:, get_obs_cols(dm)]
    summary = FitSummary(
        final_elbo, converged,
        FitParameters(ComponentArray(), ComponentArray()),
        NamedTuple()
    )
    diagnostics = FitDiagnostics(
        (;),
        (
            family = family, algorithm = algorithm === nothing ? :default : algorithm,
            adtype = adtype,
        ),
        (n_iter = n_iter, max_iter = max_iter),
        (
            final_elbo = final_elbo,
            convergence_window = conv_window,
            convergence_rtol = conv_rtol,
            convergence_atol = conv_atol,
            convergence_qtol = conv_qtol,
            q_drift = q_drift,
        )
    )
    result = VIResult(
        posterior, trace, state, n_iter, max_iter, final_elbo, converged,
        NamedTuple(), obs, coord_names, model
    )
    res = FitResult(
        method, result, summary, diagnostics,
        store_data_model ? dm : nothing, args, fit_kwargs
    )
    return _with_posterior_params(res, dm; rng = rng)
end
