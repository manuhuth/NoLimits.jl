export plot_observation_distributions

using Distributions
using Random

function _resolve_individuals(dm::DataModel, individuals_idx; default_all::Bool = false)
    n = length(get_individuals(dm))
    if individuals_idx === nothing
        return default_all ? collect(1:n) : [1]
    end
    if individuals_idx isa AbstractVector{Bool}
        length(individuals_idx) == n ||
            error("A Bool mask in individuals_idx must have length $(n) (one entry per individual); got $(length(individuals_idx)).")
        return findall(individuals_idx)
    end
    ids = individuals_idx isa AbstractVector ? collect(individuals_idx) : [individuals_idx]
    any(x -> x isa Bool, ids) &&
        error("individuals_idx must contain indices or ids, not Bool values. Pass a Bool vector of length $(n) to select by mask.")
    # An empty selection silently produced a blank figure (#210, #216).
    isempty(ids) &&
        error("individuals_idx selects no individuals. Pass at least one index or id, or omit the keyword to use all.")
    # An ID wins over a position, so integer IDs never select another individual (#488).
    out = Int[]
    for id in ids
        if haskey(dm.id_index, id)
            push!(out, dm.id_index[id])
        elseif id isa Integer && 1 <= id <= n
            push!(out, Int(id))
        else
            error("Unknown individual id $(id).")
        end
    end
    # duplicated facets break the layout
    return unique!(out)
end

function _resolve_obs_rows(obs_rows, obs_rows_all)
    if obs_rows === nothing
        return collect(1:length(obs_rows_all))
    end
    idxs = obs_rows isa AbstractVector ? collect(obs_rows) : [obs_rows]
    isempty(idxs) &&
        error("obs_rows selects no rows. Pass at least one row index, or omit the keyword to use all.")
    for idx in idxs
        1 <= idx <= length(obs_rows_all) || error("obs_rows index $(idx) out of bounds.")
    end
    return idxs
end

function _resolve_observables(dm::DataModel, observables)
    obs = get_formulas_meta(get_formulas(get_model(dm))).obs_names
    if observables === nothing
        length(obs) > 1 &&
            @warn "Multiple observables found; using the first." observable = obs[1]
        return [obs[1]]
    end
    obs_list = observables isa AbstractVector ? Symbol.(observables) : [Symbol(observables)]
    isempty(obs_list) &&
        error("observables selects no outcome. Pass at least one observable name, or omit the keyword to use the default.")
    for o in obs_list
        o in obs || error("Observable $(o) not found. Available: $(obs).")
    end
    return obs_list
end

function _mean_pmf_support(dists::Vector{Distribution}, coverage::Float64)
    vals_all = Int[]
    for d in dists
        grid = _density_grid_discrete(d, coverage)
        grid === nothing && continue
        append!(vals_all, grid.vals)
    end
    isempty(vals_all) && return Int[]
    return sort(unique(vals_all))
end
