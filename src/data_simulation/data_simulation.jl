export simulate_data
export simulate_data_model

using Random
using DataFrames
using Distributions
using OrdinaryDiffEq
using SciMLBase
using ComponentArrays

# Row-indexed variant of `_vary_row` (common.jl): when the time column is not a
# varying covariate, the fallback reads it from the data frame at `row`.
function _varying_at(dm::DataModel, ind::Individual, idx::Int, row::Int)
    vary = get_vary(get_series(ind))
    t_val = hasproperty(vary, :t) ? vary.t[idx] : get_df(dm)[row, get_time_col(dm)]
    rest = Base.structdiff(vary, NamedTuple{(:t,)})
    vals = map(v -> _vary_value_at(v, idx), rest)
    return merge((t = t_val,), vals, Base.structdiff(get_dyn(get_series(ind)), NamedTuple{(:t,)}))
end

function _sampled_random_effects_for_individual(dm::DataModel, idx::Int, re_samples)
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) && return ComponentArray(NamedTuple())
    ind = get_individuals(dm)[idx]
    info = get_re_group_info(dm).index_by_individual
    nt_pairs = Pair{Symbol, Any}[]
    for re in re_names
        re_info = getfield(info, re)
        nlevels = length(getfield(get_re_groups(ind), re))
        local_level_ids = fill(0, nlevels)
        level_ids_all = re_info.level_ids_all[idx]
        unique_pos_all = re_info.unique_pos_all[idx]
        @inbounds for k in eachindex(level_ids_all)
            pos = unique_pos_all[k]
            local_level_ids[pos] == 0 && (local_level_ids[pos] = level_ids_all[k])
        end
        sample = re_samples[re][local_level_ids[1]]
        if nlevels == 1
            push!(nt_pairs, re => (sample isa AbstractVector ? copy(sample) : sample))
            continue
        end
        if sample isa AbstractVector
            sample_copy = copy(sample)
            vals_re = Vector{typeof(sample_copy)}(undef, nlevels)
            vals_re[1] = sample_copy
            @inbounds for pos in 2:nlevels
                vals_re[pos] = copy(re_samples[re][local_level_ids[pos]])
            end
            push!(nt_pairs, re => vals_re)
        else
            vals_re = Vector{typeof(sample)}(undef, nlevels)
            vals_re[1] = sample
            @inbounds for pos in 2:nlevels
                vals_re[pos] = re_samples[re][local_level_ids[pos]]
            end
            push!(nt_pairs, re => vals_re)
        end
    end
    return ComponentArray(NamedTuple(nt_pairs))
end

# Shared DE setup for the two per-individual simulators: build the compiled
# context, solve the individual's ODE problem, and return the solution accessors
# (`nothing` for non-DE models). Draws no randomness, so factoring this out of
# the simulators leaves their RNG streams unchanged.
# Whether a formula time can lie after the span end: a parameter-dependent time, or a known
# time with a positive offset (past the span on a row whose outcome is missing, #567). A DE
# driven by dynamic covariates cannot be solved past their support, so there the known
# times stay clamped.
function _needs_offset_probe(model)
    de = get_de(model)
    de === nothing && return false
    _has_param_time_queries(model) && return true
    cov = get_covariates(model)
    isdisjoint(cov.dynamic, get_de_meta(de).fun_syms) || return false
    queries = _formula_time_queries(model, get_de_states(de), get_de_signals(de), cov)
    return any(q -> any(>(0), q[2]) || !isempty(q[3]), queries)
end

"""
    _formula_offset_end(dm, ind, θ, η, acc) -> Union{Nothing, Float64}

End time that the formula times of `ind` need outside the likelihood: parameter-dependent
times (`x(t + τ)`, #533) and known times on rows whose outcome is missing (#567). The
formulas are evaluated on the observation rows with recording accessors, and the largest offset of a requested time over its row time is added to the end
of the span, so a dense grid up to that end stays inside the solve. `nothing` when the span
suffices, the model has no such times, or no solution has an end (closed form). Crossing
nodes keep the horizon of the span end (`_sol_accessors_with_crossings`).
"""
function _formula_offset_end(dm::DataModel, ind::Individual, θ, η, acc)
    acc isa NamedTuple || return nothing
    model = get_model(dm)
    _needs_offset_probe(model) || return nothing
    is_acc(a) = a isa DEStateAccessor || a isa DESignalAccessor
    any(a -> is_acc(a) && _de_end_time(a.sol) !== nothing, values(acc)) || return nothing
    ref = Ref(-Inf)
    racc = map(a -> is_acc(a) ? _DETimeRecorder(a, ref) : a, acc)
    vary = get_vary(get_series(ind))
    dyn = get_dyn(get_series(ind))
    const_cov = get_const_cov(ind)
    t1 = Float64(last(get_tspan(ind)))
    need = t1
    for k in eachindex(vary.t)
        ref[] = -Inf
        vrow = _vary_row(vary, dyn, vary.t, k)
        try
            calculate_formulas_obs(model, θ, η, const_cov, _rec_probe(model, θ, η, const_cov, vrow), racc)
        catch err
            _is_numeric_error(err) || rethrow()
        end
        # the row itself can lie after the span end (all its offsets negative, #567)
        isfinite(ref[]) && (need = max(need, ref[], t1 + (ref[] - Float64(vrow.t))))
    end
    # margin: `t1 + τ` on the grid can round above `t1 + (t_k + τ - t_k)`
    return need > t1 ? need + 1.0e-8 * max(1.0, abs(need)) : nothing
end

# Solves with the individual's span unless a formula time needs a later end (#533, #567);
# then solves once more up to that end. A `:saveat` solve has only literal offsets, which the
# span already covers on every row.
function _sim_acc_extended(dm::DataModel, idx::Int, θ, η, tspan, acc)
    tspan === nothing || return acc
    ind = get_individuals(dm)[idx]
    get_saveat(ind) === nothing || return acc
    t1 = _formula_offset_end(dm, ind, θ, η, acc)
    t1 === nothing && return acc
    return _simulate_sol_accessors(dm, idx, θ, η; tspan = promote(first(get_tspan(ind)), t1))
end

function _simulate_sol_accessors(dm::DataModel, idx::Int, θ, η; tspan = nothing)
    model = get_model(dm)
    get_de(model) === nothing && return nothing
    ind = get_individuals(dm)[idx]
    span = tspan === nothing ? get_tspan(ind) : tspan
    const_cov = get_const_cov(ind)
    pre = calculate_prede(model, θ, η, const_cov)
    events = _private_event_callbacks(get_callbacks(ind))
    compiled, u0, cb, infusion_rates = _solve_preamble(
        dm, ind, θ, η, pre, get_helper_funs(model), get_model_funs(model), events
    )
    # crossing values come from a dense trajectory, as in plotting
    has_cross = !isempty(get_formulas_crossings(get_formulas(model)))
    if _has_ss(events)
        u0 = _ss_start_output(dm, idx, compiled, u0, events)
    end
    plan = get_closed_form_plan(dm)
    if !has_cross && is_cf_eligible(plan) && _de_states(compiled) === nothing &&
            (_cf_is_whole(plan) || cb === nothing) && !_has_ss(events)
        solver_cfg = get_solver_config(model)
        cf_alg = _resolve_ode_alg(solver_cfg.alg, dm)
        sol = _cf_dispatch_solve(
            model, compiled, u0, span, get_saveat(ind), plan,
            events, cf_alg, solver_cfg.args,
            _ode_solve_kwargs(solver_cfg.kwargs, NamedTuple(), NamedTuple()), solver_cfg;
            tstops = get_tstops(ind), knots = _get_knots(ind)
        )
        sol !== nothing &&
            return _sim_acc_extended(dm, idx, θ, η, tspan, get_de_accessors_builder(get_de(model))(sol, compiled))
    end
    f!_use = _with_infusion(get_de_f!(get_de(model)), infusion_rates)
    # Dynamic-covariate knots as problem-level tstops, as in the likelihood solve (#309).
    prob = ODEProblem(f!_use, u0, span, compiled; tstops = get_tstops(ind), maxiters = _ode_maxiters(ind))
    solver_cfg = get_solver_config(model)
    alg = _resolve_ode_alg(solver_cfg.alg, dm)
    sc = (stiffness_check = solver_cfg.stiffness_check, fallback_kwargs = solver_cfg.fallback_kwargs)
    reset! = events === nothing ? nothing :
        _CrossingReset((), Base.RefValue{Bool}[], (), events)
    if has_cross || get_saveat(ind) === nothing
        if infusion_rates !== nothing
            alg = _eager_interpolant(alg)
            sc_fb = _eager_interpolant(solver_cfg.fallback_alg)
        else
            sc_fb = solver_cfg.fallback_alg
        end
        solve_kwargs = _ode_solve_kwargs(
            solver_cfg.kwargs, NamedTuple(), (dense = true,)
        )
        sol = cb === nothing ?
            _solve_with_fallback(prob, alg, sc_fb, solver_cfg.args, reset!; sc..., solve_kwargs...) :
            _solve_with_fallback(prob, alg, sc_fb, solver_cfg.args, reset!; sc..., solve_kwargs..., callback = cb)
    else
        solve_kwargs = _ode_solve_kwargs(
            solver_cfg.kwargs, NamedTuple(),
            (saveat = get_saveat(ind), save_everystep = false, dense = false)
        )
        sol = cb === nothing ?
            _solve_with_fallback(prob, alg, solver_cfg.fallback_alg, solver_cfg.args, reset!; sc..., solve_kwargs...) :
            _solve_with_fallback(prob, alg, solver_cfg.fallback_alg, solver_cfg.args, reset!; sc..., solve_kwargs..., callback = cb)
    end
    SciMLBase.successful_retcode(sol) || (_nan_if_failed!(sol, idx); return _FailedSolve())
    return _sim_acc_extended(dm, idx, θ, η, tspan, _sol_accessors_with_crossings(model, sol, compiled, θ, η, const_cov; tend = last(get_tspan(ind))))
end

# Stands for the accessors of a failed solve: its outcomes are NaN without evaluating the
# formulas, since most outcome distributions reject NaN parameters.
struct _FailedSolve end
_nan_cell(cell) = cell isa AbstractArray ? fill(NaN, size(cell)) : NaN

# Shared per-(i, row, col) simulation body for both individual simulators. `check_df`
# supplies the missing-status source, `store(col, i, row, val)` records a drawn value,
# and `on_missing(col, i, row)` runs when a masked entry is skipped. The HMM hidden-state
# draw and `hmm_states` update happen before the missing check to keep the RNG stream
# identical whether or not an entry is masked.
function _simulate_obs_rows!(
        dm::DataModel, idx::Int, θ, η, sol_accessors, rng,
        replace_missings::Bool, check_df, store, on_missing; noise::Bool = true
    )
    model = get_model(dm)
    ind = get_individuals(dm)[idx]
    obs_rows = get_obs_rows(get_row_groups(dm))[idx]
    const_cov = get_const_cov(ind)
    obs_cols = get_obs_cols(dm)
    rowwise_re = _needs_rowwise_random_effects(dm, idx; obs_only = true)
    hmm_states = Dict{Symbol, Int}()
    hmm_probs = Dict{Symbol, Vector{Float64}}()
    if sol_accessors isa _FailedSolve
        for (i, row) in enumerate(obs_rows), col in obs_cols
            cell = check_df[row, col]
            if !replace_missings && ismissing(cell)
                on_missing(col, i, row)
            else
                val = _nan_cell(cell)
                store(col, i, row, replace_missings ? val : _keep_missing_components(val, cell))
            end
        end
        return nothing
    end
    # The state from row to row follows the simulated outcomes `y_sim`, not the observed ones.
    helpers = get_helper_funs(model)
    rec = nothing
    ar = _car1_state(length(obs_cols), Float64)
    y_sim = Dict{Symbol, Any}()
    vary_prev = nothing
    for (i, row) in enumerate(obs_rows)
        vary = _varying_at(dm, ind, i, row)
        η_row = _row_random_effects_at(dm, idx, i, η, rowwise_re; obs_only = true)
        if _has_recursion(helpers)
            ctx = (; prede = calculate_prede(model, θ, η_row isa NamedTuple ? ComponentArray(η_row) : η_row, const_cov), helpers)
            rec = i == 1 ? _rec_start(Float64, ctx, const_cov) :
                _rec_update(Float64, rec, ctx, const_cov, vary_prev, (; (c => get(y_sim, c, missing) for c in obs_cols)...), vary)
            vary_prev = vary
            empty!(y_sim)
            vary = _rec_row(vary, rec)
        end
        obs = sol_accessors === nothing ?
            calculate_formulas_obs(model, θ, η_row, const_cov, vary) :
            calculate_formulas_obs(model, θ, η_row, const_cov, vary, sol_accessors)
        for (j, col) in enumerate(obs_cols)
            dist = getproperty(obs, col)
            if !noise
                # Propagate the hidden-state probabilities instead of a sampled path, so
                # the value is E[y] over the hidden-state path and the emission noise.
                if _is_hmm_dist(dist)
                    dist isa CoarsedObservedStatesMarkovModel &&
                        error("simulate_data(noise = false): outcome $(col) is a coarsed (set-valued) Markov outcome, which has no mean.")
                    p = get(hmm_probs, col, nothing)
                    dist = p === nothing ? dist : _hmm_with_initial_probs(dist, p)
                    hmm_probs[col] = _sanitize_hmm_probs(probabilities_hidden_states(dist))
                end
                if !replace_missings && ismissing(check_df[row, col])
                    on_missing(col, i, row)
                    continue
                end
                val = _sim_mean(dist, col)
            elseif _is_hmm_dist(dist)
                prev_state = get(hmm_states, col, 0)
                state = prev_state == 0 ?
                    _sample_hmm_hidden_state(rng, dist) :
                    _sample_hmm_hidden_state(rng, dist, prev_state)
                hmm_states[col] = state
                if !replace_missings && ismissing(check_df[row, col])
                    on_missing(col, i, row)
                    continue
                end
                val = _hmm_emission_rand(rng, dist, state)
            else
                if !replace_missings && ismissing(check_df[row, col])
                    on_missing(col, i, row)
                    continue
                end
                if dist isa CAR1
                    p = _car1_predict(dist, ar, j)
                    val = rand(rng, _car1_given(dist, p))
                    _car1_push!(ar, dist, p, val, j)
                else
                    val = _rand_outcome(rng, dist)
                end
            end
            if val isa Number && (isnan(val) || isinf(val))
                _warn_bad_value(dm, row, col, dist, val)
            end
            val = _cell_shape(val, check_df[row, col])
            !replace_missings && (val = _keep_missing_components(val, check_df[row, col]))
            rec === nothing || (y_sim[col] = val)
            store(col, i, row, val)
        end
    end
    return nothing
end

# A user-written distribution without a `rand` method ends in an error about `iterate`.
function _rand_outcome(rng, dist)
    return try
        rand(rng, dist)
    catch e
        e isa MethodError && e.f === iterate && e.args[1] === dist || rethrow()
        D = nameof(typeof(dist))
        throw(ArgumentError("The outcome distribution $(D) cannot be simulated: it has no method for random draws. Define `Base.rand(rng::Random.AbstractRNG, d::$(D))`."))
    end
end

# Missing components of a partially observed vector cell stay missing (#575). The
# multivariate HMM likelihood marginalises over them; MvNormal and SklarDist outcomes
# reject such cells (#249), as they reject the input. Array cells under `product_distribution`
# or an isotropic/diagonal `MvNormal` keep them too (#719).
function _keep_missing_components(val, cell)
    (val isa AbstractArray && cell isa AbstractArray && length(val) == length(cell) && any(ismissing, cell)) ||
        return val
    out = similar(val, Union{Missing, eltype(val)})
    for k in eachindex(out, cell)
        out[k] = ismissing(cell[k]) ? missing : val[k]
    end
    return out
end

# Never replaces the column: `_widen_sim_cols!` made it take any draw.
function _set_sim_cell!(df::DataFrame, row, col, val)
    df[row, col] = val
    return nothing
end

# An `MvNormal` draw for an array cell (e.g. an image) takes the cell's shape (#719).
_cell_shape(val, cell) = val
_cell_shape(val::AbstractVector, cell::AbstractArray) =
    (ndims(cell) > 1 && length(val) == length(cell)) ? reshape(val, size(cell)) : val

function _simulate_individual!(
        df::DataFrame, dm::DataModel, idx::Int, θ, re_samples, rng, replace_missings::Bool,
        noise::Bool = true
    )
    η = _sampled_random_effects_for_individual(dm, idx, re_samples)
    sol_accessors = _simulate_sol_accessors(dm, idx, θ, η)
    _simulate_obs_rows!(
        dm, idx, θ, η, sol_accessors, rng, replace_missings, df,
        (col, i, row, val) -> _set_sim_cell!(df, row, col, val),
        (col, i, row) -> nothing; noise = noise
    )
    return nothing
end

function _sim_mean(dist, col::Symbol)
    try
        return dist isa Distributions.MultivariateDistribution ? _re_mean(dist) : mean(dist)
    catch err
        err isa MethodError || rethrow()
        error("simulate_data(noise = false): outcome $(col) has a $(nameof(typeof(dist))) distribution, for which no `mean` method is available.")
    end
end

function _warn_bad_value(dm::DataModel, row::Int, col::Symbol, dist, val)
    id_val = get_df(dm)[row, get_primary_id(dm)]
    t_val = get_df(dm)[row, get_time_col(dm)]
    dist_str = string(typeof(dist))
    param_str = ""
    try
        param_str = string(Distributions.params(dist))
    catch
        param_str = "unavailable"
    end
    kind = isnan(val) ? "NaN" : "Inf"
    @warn "Invalid simulated value ($(kind))" individual = id_val row = row time = t_val outcome = col distribution = dist_str params = param_str value = val
    return nothing
end

# `level_dists`, if given, receives each level's distribution (for `random_effects` checks).
function _sample_random_effects(dm::DataModel, rng, θ; level_dists = nothing)
    model = get_model(dm)
    re_names = get_re_names(get_random(model))
    isempty(re_names) && return Dict{Symbol, Any}()
    re_groups = get_re_groups(get_random(model))
    re_values = get_re_group_info(dm).values
    re_index_by_row = get_re_group_info(dm).index_by_row
    cov = get_covariates(model)

    model_funs = get_model_funs(model)
    helpers = get_helper_funs(model)
    create = create_random_effect_distribution(get_random(model))

    samples = Dict{Symbol, Vector{Any}}()
    for re in re_names
        group_vals = getfield(re_values, re)
        index_by_row = getfield(re_index_by_row, re)
        # All rows of each level: a constant covariate may be missing on some of them.
        level_rows = [Int[] for _ in eachindex(group_vals)]
        for i in eachindex(index_by_row)
            push!(level_rows[index_by_row[i]], i)
        end
        vals = Vector{Any}(undef, length(group_vals))
        ds = Vector{Any}(undef, length(group_vals))
        for gidx in eachindex(group_vals)
            const_cov = _build_const_cov(cov, get_df(dm), level_rows[gidx])
            ds[gidx] = getproperty(create(θ, const_cov, model_funs, helpers), re)
            vals[gidx] = rand(rng, ds[gidx])
        end
        samples[re] = vals
        level_dists === nothing || (level_dists[re] = ds)
    end
    return samples
end

# User-supplied random effects in the per-level layout of `_sample_random_effects`;
# `drawn` gives the expected names, levels and shapes.
function _supplied_random_effects(dm::DataModel, src::AbstractDataFrame, drawn, dists)
    groups = get_re_groups(get_random(get_model(dm)))
    levels = get_re_group_info(dm).values
    out = Dict{Symbol, Vector{Any}}()
    for (re, vals) in drawn
        col = getfield(groups, re)
        names = flatten_re_names(re, vals[1])
        _check_re_columns(dm, re, names)
        missing_cols = [n for n in vcat(col, names) if !hasproperty(src, n)]
        isempty(missing_cols) ||
            error("random_effects is missing column(s) $(join(missing_cols, ", ")) for random effect $(re) (grouping column $(col)).")
        out[re] = map(enumerate(getfield(levels, re))) do (g, level)
            rows = findall(isequal(level), src[!, col])
            isempty(rows) &&
                error("random_effects has no row with $(col) = $(repr(level)) for random effect $(re).")
            x = identity.([src[r, n] for r in rows, n in names])
            all(r -> isequal(x[r, :], x[1, :]), axes(x, 1)) ||
                error("random_effects: $(re) differs across the rows with $(col) = $(repr(level)).")
            v = vals[g] isa Number ? x[1, 1] : reshape(x[1, :], size(vals[g]))
            _checked_re_value(re, level, v, vals[g], dists[re][g])
        end
    end
    return out
end

function _supplied_random_effects(dm::DataModel, src::Union{NamedTuple, AbstractDict}, drawn, dists)
    nt = _as_namedtuple(src)
    groups = get_re_groups(get_random(get_model(dm)))
    # A DataFrame per random effect, such as the output of get_random_effects (#576).
    nt = NamedTuple{keys(nt)}(
        Tuple(
            (v isa AbstractDataFrame && haskey(drawn, re)) ?
                _re_level_map(dm, re, v, getfield(groups, re), drawn[re][1]) : v
                for (re, v) in Base.pairs(nt)
        )
    )
    spec = _normalize_constants_re(dm, nt; label = "random_effects")
    levels = get_re_group_info(dm).values
    out = Dict{Symbol, Vector{Any}}()
    for (re, vals) in drawn
        haskey(spec, re) || error("random_effects has no entry for random effect $(re).")
        d = getfield(spec, re)
        out[re] = map(enumerate(getfield(levels, re))) do (g, level)
            haskey(d, level) ||
                error("random_effects for $(re) has no value for level $(repr(level)).")
            _checked_re_value(re, level, d[level], vals[g], dists[re][g])
        end
    end
    return out
end

# level => value from a DataFrame with the grouping column `col` and the value column(s)
# of get_random_effects (`η_1`, ...; `value` with `flatten = false`) or of simulate_data.
function _re_level_map(dm::DataModel, re::Symbol, df::AbstractDataFrame, col::Symbol, template)
    names = hasproperty(df, :value) ? [:value] :
        template isa Number ? [re !== col && hasproperty(df, re) ? re : Symbol(re, "_1")] :
        flatten_re_names(re, template)
    # with the time column it is a table of data rows, not that of get_random_effects
    hasproperty(df, get_time_col(dm)) && _check_re_columns(dm, re, names)
    missing_cols = [n for n in vcat(col, names) if !hasproperty(df, n)]
    isempty(missing_cols) ||
        error("random_effects for $(re) is a DataFrame without the column(s) $(join(missing_cols, ", ")).")
    allunique(df[!, col]) ||
        error("random_effects for $(re) has more than one row per level of $(col) (e.g. the output of sample_random_effects); pass one row per level.")
    cell = names == [:value] || template isa Number
    return Dict{Any, Any}(
        df[r, col] => (cell ? df[r, names[1]] : reshape([df[r, n] for n in names], size(template)))
            for r in 1:nrow(df)
    )
end

function _checked_re_value(re::Symbol, level, v, template, dist)
    ok = template isa Number ? v isa Real :
        (v isa AbstractArray{<:Real} && size(v) == size(template))
    ok || error(
        "random_effects: $(re) at level $(repr(level)) must be " *
            (template isa Number ? "a real number" : "a real array of size $(size(template))") *
            ", got $(repr(v))."
    )
    all(isfinite, v) || error("random_effects: $(re) at level $(repr(level)) must be finite, got $(v).")
    # A value of probability 0 under the model (#576); distributions without an
    # `insupport` method (e.g. NormalizingPlanarFlow) are not checked.
    ok = try
        insupport(dist, v)
    catch err
        err isa MethodError ? true : rethrow()
    end
    ok || throw(ArgumentError("random_effects: $(re) at level $(repr(level)) is $(v), outside the support of its distribution $(dist)."))
    return float.(v)
end

# `simulate_data` does not attach a random effect in columns of the data: they still hold the data.
function _check_re_columns(dm::DataModel, re::Symbol, names)
    taken = filter(n -> _is_data_column(dm, n), names)
    isempty(taken) ||
        error("random_effects: the data already use the column(s) $(join(taken, ", ")) of the random effect $(re), so a table such as the output of simulate_data holds the data there, not the random effect. Pass the values by level, e.g. (; $(re) = Dict(level => value)), or rename the random effect.")
    return nothing
end

# Columns `simulate_data` must not replace with random-effect values.
function _is_data_column(dm::DataModel, c::Symbol)
    cfg = dm.config
    events = cfg.evid_col === nothing ? () :
        (cfg.evid_col, cfg.amt_col, cfg.rate_col, cfg.cmt_col, cfg.ss_col, cfg.ii_col, cfg.addl_col)
    model = get_model(dm)
    return c in (cfg.primary_id, cfg.time_col, cfg.weights_col, _lik_weights_col(dm), events...) ||
        c in cfg.obs_cols || c in values(get_re_groups(get_random(model))) ||
        _is_covariate_column(model, c)
end

function _attach_random_effects!(df::DataFrame, dm::DataModel, re_samples)
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) && return nothing
    index_by_row = get_re_group_info(dm).index_by_row
    for re in re_names
        vals = re_samples[re]
        idxs = getfield(index_by_row, re)
        first_val = vals[1]
        flat_names = flatten_re_names(re, first_val)
        taken = filter(n -> _is_data_column(dm, n), flat_names)
        if !isempty(taken)
            @warn "simulate_data does not attach the values of the random effect $(re): the data already use the column(s) $(join(taken, ", "))."
            continue
        end
        flat_vals = [Vector{Any}(undef, nrow(df)) for _ in flat_names]
        for row in 1:nrow(df)
            v = vals[idxs[row]]
            vflat = flatten_re_values(v)
            for j in eachindex(flat_vals)
                flat_vals[j][row] = vflat[j]
            end
        end
        for (j, name) in enumerate(flat_names)
            df[!, name] = identity.(flat_vals[j])
        end
    end
    return nothing
end

_n_missing_entries(x) = ismissing(x) ? 1 : x isa AbstractVector ? count(ismissing, x) : 0

# Every outcome column takes draws of any type during the loop (`Any`): replacing a column
# there would lose what other tasks write into the old one.
function _widen_sim_cols!(df::DataFrame, cols)
    types = Pair{Symbol, Type}[]
    for col in cols
        push!(types, col => eltype(df[!, col]))
        df[!, col] = convert(Vector{Any}, df[!, col])
    end
    return types
end

# Integer columns whose draws are all integer (counts, categories) keep their eltype; an
# integer or Float32 column with continuous draws becomes Float64.
function _narrow_sim_cols!(df::DataFrame, types)
    for (col, T) in types
        S = nonmissingtype(T)
        c = df[!, col]
        if S === Union{}
            c = identity.(c)
            df[!, col] = nonmissingtype(eltype(c)) <: Real ? convert(Vector{Union{Missing, Float64}}, c) : c
        elseif !(S <: Real)
            df[!, col] = all(x -> x isa T, c) ? convert(Vector{T}, c) : identity.(c)
        elseif !all(x -> x isa Union{Missing, Real}, c)
            df[!, col] = identity.(c)     # vectors or labels over number placeholders
        else
            W = promote_type(S, Float64)
            df[!, col] = convert(Vector{T >: Missing ? Union{Missing, W} : W}, c)
            S <: Integer || continue
            try
                df[!, col] = convert(Vector{T}, df[!, col])
            catch err
                err isa InexactError || rethrow(err)
            end
        end
    end
    return df
end

function _resolve_sim_theta(dm::DataModel, theta_untransformed)
    fe = get_fixed(get_model(dm))
    if theta_untransformed === nothing
        return get_θ0_untransformed(fe)
    end
    θ = theta_untransformed isa ComponentArray ? theta_untransformed :
        ComponentArray(_as_namedtuple(theta_untransformed))
    for name in get_names(fe)
        hasproperty(θ, name) || error("theta_untransformed is missing parameter $(name).")
    end
    # Unknown names were discarded silently and non-finite values produced NaN/Inf
    # observations with only a downstream "Invalid simulated value" warning (#221).
    _validate_theta_override(dm, θ, "theta_untransformed")
    return θ
end

"""
    simulate_data(dm::DataModel; rng, replace_missings, serialization, theta_untransformed,
                  random_effects, noise) -> DataFrame

Simulate observations from a `DataModel` using the provided parameter values, or the model's initial parameter values if none are given.


Random effects are drawn from their prior distributions (or taken from `random_effects`)
and observation columns are replaced with draws from the model's observation distributions
(or their means with `noise = false`). The random-effect values are attached as columns
(`η` for a scalar random effect, `η_1`, `η_2`, ... for a vector-valued one). Other columns
are left unchanged; a random effect whose column name the data already use (for example a
grouping or covariate column) is not attached, with a warning. The outcomes of an individual whose ODE solve fails are `NaN`, with one
warning per call.

# Keyword Arguments
- `rng::AbstractRNG = Random.default_rng()`: random-number generator.
- `replace_missings::Bool = false`: if `true`, fill `missing` observation entries with
  simulated values; otherwise leave them as `missing`. For vector-valued outcomes this
  also applies to the missing components of a partially observed vector.
- `serialization::SciMLBase.EnsembleAlgorithm = EnsembleSerial()`: parallelisation
  strategy (e.g. `EnsembleThreads()`). The `serialization` stored in the `DataModel` is
  not read here; [`simulate_data_model`](@ref) uses it as its default.
- `theta_untransformed = nothing`: fixed-effect parameter vector used for simulation on
  the natural scale. If `nothing`, use the model's declared initial values (`θ0`).
- `random_effects = nothing`: random-effect values to simulate at instead of drawing them.
  Either a `DataFrame` holding each random effect's grouping column and its attached
  columns, such as the output of an earlier `simulate_data` call (an error for a random
  effect that is not attached because the data use its column name), or a `NamedTuple` keyed
  by random-effect name and then group level, as `constants_re` in `fit_model`
  (`(; η = (; A = 0.1, B = -0.2))`; a `Dict` for non-`Symbol` levels). An entry of that
  `NamedTuple` may also be a `DataFrame` with one row per level, so the output of
  [`get_random_effects`](@ref) can be passed directly. Every random effect and every level
  in `dm` needs a finite value of the declared shape inside the support of its
  distribution; anything else throws (an `ArgumentError` for a value outside the support).
  The random effects are still drawn and discarded, so the observation draws equal those of
  the call without `random_effects` and the same `rng` seed.
- `noise::Bool = true`: if `false`, each observation is the mean of its observation
  distribution at the given parameters and random effects, and `rng` is used only for
  random effects. For censored outcomes whose base distribution has a censored `mean`
  method in Distributions.jl (e.g. `Normal`, `Exponential`, `Uniform`) this is the mean of
  the censored distribution (including the mass at the bounds); other censored and
  truncated outcomes throw. For HMM and observed-states Markov outcomes it is the
  mean over the hidden-state path: the state probabilities are propagated from row to row
  instead of a sampled state. An outcome whose distribution has no `mean` method
  (including coarsed Markov outcomes) throws; a mean that is `NaN` or infinite (e.g.
  `Cauchy`) is returned with the usual invalid-value warning.

# Returns
A copy of `dm.df` with simulated observation values.
"""
function simulate_data(
        dm::DataModel; rng::AbstractRNG = Random.default_rng(),
        replace_missings::Bool = false,
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleSerial(),
        theta_untransformed = nothing,
        random_effects = nothing,
        noise::Bool = true
    )
    _check_re_correlation(dm, "simulate_data")
    _check_serialization(serialization)
    df = deepcopy(get_df(dm))
    θ = _resolve_sim_theta(dm, theta_untransformed)
    orig_types = _widen_sim_cols!(df, get_obs_cols(dm))
    _WARNED_FAILED_SOLVE[] = false
    _resolve_ode_alg(get_solver_config(get_model(dm)).alg, dm)     # once, not in every thread

    re_dists = random_effects === nothing ? nothing : Dict{Symbol, Vector{Any}}()
    re_samples = _sample_random_effects(dm, rng, θ; level_dists = re_dists)
    random_effects === nothing ||
        (re_samples = _supplied_random_effects(dm, random_effects, re_samples, re_dists))
    _attach_random_effects!(df, dm, re_samples)

    # One child stream per individual, so seeded output does not depend on the
    # serialization or the thread count (#497).
    seeds = rand(rng, UInt, length(get_individuals(dm)))
    if serialization isa SciMLBase.EnsembleThreads
        try
            Threads.@threads for i in eachindex(seeds)
                _simulate_individual!(df, dm, i, θ, re_samples, Random.Xoshiro(seeds[i]), replace_missings, noise)
            end
        catch e
            throw(_nl_unwrap_exception(e))  # same exception as the serial path (#497)
        end
    else
        for i in eachindex(seeds)
            _simulate_individual!(df, dm, i, θ, re_samples, Random.Xoshiro(seeds[i]), replace_missings, noise)
        end
    end

    _narrow_sim_cols!(df, orig_types)

    # With the default `replace_missings=false` a frame whose outcomes were mostly
    # `missing` comes back looking simulated but is not (#212).
    if !replace_missings
        skipped = sum(c -> sum(_n_missing_entries, df[!, c]; init = 0), get_obs_cols(dm); init = 0)
        skipped > 0 &&
            @info "simulate_data left $(skipped) missing observation entries (cells or vector components) untouched (replace_missings=false). Pass replace_missings=true to simulate them."
    end
    return df
end

"""
    simulate_data_model(dm::DataModel; rng, replace_missings, serialization, theta_untransformed,
                        random_effects, noise) -> DataModel

Simulate observations from a `DataModel` and return a new `DataModel` wrapping the
simulated data.

Calls [`simulate_data`](@ref) and constructs a fresh `DataModel` from the resulting
`DataFrame`, preserving the original model, id columns, and serialization settings.

# Keyword Arguments
- `rng::AbstractRNG = Random.default_rng()`: random-number generator.
- `replace_missings::Bool = false`: forwarded to [`simulate_data`](@ref).
- `serialization::SciMLBase.EnsembleAlgorithm`: parallelisation strategy; defaults to
  the strategy stored in `dm`.
- `theta_untransformed = nothing`: fixed-effect parameter vector used for simulation on
  the natural scale. Forwarded to [`simulate_data`](@ref).
- `random_effects = nothing`, `noise::Bool = true`: forwarded to [`simulate_data`](@ref).
"""
function simulate_data_model(
        dm::DataModel; rng::AbstractRNG = Random.default_rng(),
        replace_missings::Bool = false,
        serialization::SciMLBase.EnsembleAlgorithm = dm.config.serialization,
        theta_untransformed = nothing,
        random_effects = nothing,
        noise::Bool = true
    )
    df_sim = simulate_data(
        dm;
        rng = rng,
        replace_missings = replace_missings,
        serialization = serialization,
        theta_untransformed = theta_untransformed,
        random_effects = random_effects,
        noise = noise
    )
    cfg = dm.config
    return DataModel(
        get_model(dm), df_sim;
        primary_id = cfg.primary_id,
        time_col = cfg.time_col,
        evid_col = cfg.evid_col,
        amt_col = cfg.amt_col,
        rate_col = cfg.rate_col,
        cmt_col = cfg.cmt_col,
        ss_col = cfg.ss_col,
        ii_col = cfg.ii_col,
        addl_col = cfg.addl_col,
        t0 = cfg.t0,
        serialization = serialization,
        weights = cfg.weights_col,
        likelihood_weights = _lik_weights_col(dm)
    )
end
