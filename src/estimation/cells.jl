# Laplace and FOCEI fits of formula models with random effects inside the person (occasions, items).
# Given the random effects the rows are independent, so every combination of levels can be an
# individual of its own: the batches, their random effects and the objective stay the same, but each
# derivative pass has the few effects of one combination instead of all of the person, and
# block_arrow.jl eliminates the inner effects.

# The data model with these individuals; nothing: outside the scope, or it would not pay: it does from
# `min_effects` random effects per person on, with several rows per combination and with one
# (measured: 7 and 10 with Laplace; any number and 20 with FOCEI). A curvature of a method developer may
# hold values per person, so it gets the persons.
_cell_data_model(dm::DataModel, ::ExactHessianCurvature) = _cell_data_model(dm, (7, 10))
_cell_data_model(dm::DataModel, ::FisherInformationCurvature) = _cell_data_model(dm, (0, 20))
_cell_data_model(::DataModel, ::AbstractCurvature) = nothing
# shortcut: formula models without weights only; ODE models need the rows of a person together.
function _cell_data_model(@nospecialize(dm::DataModel), min_effects::NTuple{2, Int})
    model, cfg, rc = get_model(dm), dm.config, get_laplace_cache(get_re_group_info(dm))
    levels = unique([cfg.primary_id; collect(Symbol, values(get_re_groups(get_random(model))))])
    length(levels) > 1 || return nothing
    (get_de(model) === nothing && cfg.evid_col === nothing && rc !== nothing) || return nothing
    (get_weights(dm) === nothing && get_likelihood_weights(dm) === nothing) || return nothing
    isempty(model.covariates.covariates.dynamic) || return nothing     # interpolated over the person's rows
    # a recursion links the rows of a person, `re_correlation` its levels; a mixture needs its batch as one individual
    (_re_corr(dm) === nothing && !_has_recursion(get_helper_funs(model)) && !_re_kink_possible(dm)) || return nothing
    df = get_df(dm)
    cols = [_get_col(df, c) for c in levels]
    # messages name the individuals by this column and its values
    id = Symbol(join(levels, ", "))
    cell = ["(" * join((c[r] for c in cols), ", ") * ")" for r in 1:size(df, 1)]
    n, nc = length(get_individuals(dm)), length(unique(zip(cols...)))
    length(unique(cell)) == nc || return nothing      # two combinations with one text
    nc >= 2n || return nothing
    effects = sum(sum(length(l) * d for (l, d) in zip(ids, rc.dims)) for ids in rc.ind_level_ids) / n
    effects >= min_effects[length(cell) >= 2nc ? 1 : 2] || return nothing
    return try
        with_logger(NullLogger()) do      # its messages came with the data model of the user
            first_dists = _probe_first_observation_distributions(
                model, df; primary_id = cfg.primary_id, time_col = cfg.time_col, evid_col = nothing
            )
            any(d -> _is_hmm_dist(d) || d isa CAR1, values(first_dists)) && return nothing     # sequential
            dfc = copy(df)
            dfc[!, id] = cell
            DataModel(model, dfc; primary_id = id, time_col = cfg.time_col, t0 = cfg.t0, serialization = cfg.serialization)
        end
    catch err
        err isa InterruptException && rethrow()
        nothing      # a check of the constructor that the smaller individuals do not pass
    end
end

# The individuals of the fit, for standard errors and profiles of dm. `by_batch`: scores are summed per batch,
# so the batches must be those of dm; without an effect of the person its cells are batches of their own.
function _cells_or_persons(dm::DataModel, curvature, constants_re, by_batch::Bool = false)
    cells = curvature === nothing ? nothing : _cell_data_model(dm, curvature)
    cells === nothing && return dm
    nb(d) = length(_build_re_batch_infos(d, constants_re)[2])
    return by_batch && nb(cells) != nb(dm) ? dm : cells
end

# The fit of dm by the fit of its cells: the modes in the order of the batches of dm
function _fit_cells(cells::DataModel, dm::DataModel, args...; constants_re, store_data_model, kw...)
    res = _fit_laplace_family(cells, args...; constants_re, store_data_model = true, kw...)
    r = res.result
    labels(d) = map(x -> x.levels, get_laplace_cache(get_re_group_info(d)).re_index)
    lc, lp = labels(cells), labels(dm)
    modes = [Dict{Any, Vector{Float64}}() for _ in lc]
    for (info, b) in zip(_build_re_batch_infos(cells, constants_re)[2], r.eb_modes), (ri, re) in enumerate(get_re_info(info))
        foreach((id, rg) -> modes[ri][lc[ri][id]] = b[rg], re.map.levels, re.ranges)
    end
    eb_modes = map(_build_re_batch_infos(dm, constants_re)[2]) do info
        Float64[x for (ri, re) in enumerate(get_re_info(info)) for id in re.map.levels for x in modes[ri][lp[ri][id]]]
    end
    return FitResult(
        res.method, FrequentistREResult(r.solution, r.objective, r.iterations, r.raw, r.notes, eb_modes), res.summary,
        res.diagnostics, store_data_model ? dm : nothing, res.fit_args,
        _with_data_fingerprint(res.fit_kwargs, dm, store_data_model)
    )
end
