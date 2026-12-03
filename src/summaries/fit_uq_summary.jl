export FitResultSummary
export UQResultSummary
export summarize

using Statistics
using MCMCChains
using Random

"""
    FitResultSummary

Structured summary of a [`FitResult`](@ref). Created by `summarize(res)` or
`summarize(res, uq)`. Contains per-parameter rows with estimates and optional
standard errors, outcome coverage statistics, and random-effects summaries.
Displayed via `Base.show`.
"""
struct FitResultSummary
    method::Symbol
    inference::Symbol
    scale::Symbol
    objective::Any
    converged::Any
    iterations::Any
    loglikelihood::Union{Nothing, Float64}
    include_non_se::Bool
    n_parameters_total::Int
    n_parameters_reported::Int
    n_parameters_uq_eligible::Int
    parameter_rows::Vector{NamedTuple}
    coverage_rows::Vector{NamedTuple}
    n_obs_total::Union{Nothing, Int}
    n_missing_total::Union{Nothing, Int}
    random_effect_label::String
    random_effect_rows::Vector{NamedTuple}
    notes::Vector{String}
end

"""
    UQResultSummary

Structured summary of a [`UQResult`](@ref). Created by `summarize(uq)`. Contains
per-parameter rows with point estimates, standard errors, and confidence/credible
intervals. Displayed via `Base.show`.
"""
struct UQResultSummary
    backend::Symbol
    source_method::Symbol
    inference::Symbol
    scale::Symbol
    objective::Any
    level::Union{Nothing, Float64}
    interval_label::String
    include_non_se::Bool
    n_parameters_total::Int
    n_parameters_reported::Int
    n_parameters_uq_eligible::Int
    parameter_rows::Vector{NamedTuple}
    coverage_rows::Vector{NamedTuple}
    n_obs_total::Union{Nothing, Int}
    n_missing_total::Union{Nothing, Int}
    random_effect_label::String
    random_effect_rows::Vector{NamedTuple}
    notes::Vector{String}
end

# Fixed 4-decimal string that keeps trailing zeros (e.g. 1.5 -> "1.5000"), built with
# integer scaling so no Printf dependency is needed.
function _fixed4(xv::Float64)
    scaled = round(Int64, abs(xv) * 10_000)
    ip, fp = divrem(scaled, 10_000)
    s = string(ip) * "." * lpad(string(fp), 4, '0')
    return (signbit(xv) && scaled != 0) ? "-" * s : s
end

function _fq_fmt_num(x)
    x === nothing && return "-"
    x isa Missing && return "-"
    x isa Real || return string(x)
    xv = Float64(x)
    isfinite(xv) || return string(xv)
    # Nonzero values that would collapse to 0.0000 at 4 decimals, or are too large for
    # fixed-point Int64 scaling, keep 4 significant digits so no information is lost.
    if xv != 0 && (round(xv; digits = 4) == 0 || abs(xv) >= 1.0e14)
        return string(round(xv; sigdigits = 4))
    end
    return _fixed4(xv)
end

function _fq_fmt_objective(x)
    x === nothing && return "-"
    x isa Missing && return "-"
    if x isa Real
        xv = Float64(x)
        isfinite(xv) || return "-"
    end
    return _fq_fmt_num(x)
end

function _fq_scale_symbol(scale::Union{Symbol, AbstractString})
    scale = _as_symbol(scale)
    scale in (:natural, :transformed) || error("scale must be :natural or :transformed.")
    return scale
end

@inline _fq_inference_from_method(method::FittingMethod) = (
        method isa MCMC ||
        method isa VI
    ) ? :bayesian :
    :frequentist
@inline _fq_inference_from_uq(uq::UQResult) = (
        uq.backend == :chain ||
        uq.backend == :mcmc_refit
    ) ? :bayesian :
    :frequentist

# Returns (value, notes): a caught accessor failure becomes a summary note instead of a
# silent `nothing` (#237).
function _fq_try_loglikelihood(res::FitResult, dm::Union{Nothing, DataModel})
    try
        ll = dm === nothing ? get_loglikelihood(res) : get_loglikelihood(dm, res)
        isfinite(ll) && return (Float64(ll), String[])
        return (nothing, ["Log-likelihood is not finite ($(ll))."])
    catch err
        message = rstrip(==('.'), sprint(showerror, err))
        note = "Log-likelihood unavailable: $(message)."
        if dm === nothing && !occursin("get_loglikelihood(dm, res)", message)
            note *= " Pass an explicit DataModel to `get_loglikelihood`."
        end
        return (nothing, [note])
    end
end

function _fq_try_iterations(res::FitResult)
    try
        return get_iterations(res)
    catch
        return missing
    end
end

function _fq_try_outcome_coverage(dm::Union{Nothing, DataModel})
    dm === nothing && return (
        NamedTuple[], nothing, nothing,
        ["Data coverage unavailable: FitResult does not store DataModel."],
    )
    # Coverage counts observation rows only; event rows (EVID != 0) carry no outcome and
    # used to be counted as missing observations (#237).
    obs_rows = _collect_obs_rows(dm)
    rows = NamedTuple[]
    notes = String[]
    n_obs_total = 0
    n_missing_total = 0
    for col in get_obs_cols(dm)
        v = getproperty(get_df(dm), col)[obs_rows]
        miss = count(ismissing, v)
        obs = length(v) - miss
        unit = any(x -> x isa AbstractVector, v) ? :vector_row : :row
        n_obs_total += obs
        n_missing_total += miss
        push!(rows, (; outcome = col, n_obs = obs, n_missing = miss, unit = unit))
    end
    any(r -> r.unit == :vector_row, rows) && push!(
        notes,
        "Coverage counts are joint observation rows, not vector components, for " *
            "vector-valued outcomes (unit = vector_row)."
    )
    return (rows, n_obs_total, n_missing_total, notes)
end

function _fq_role_by_parent(model::Model)
    fe = get_fixed(model)
    fixed_names = get_names(fe)
    fixed_set = Set(fixed_names)

    re_parents = Set{Symbol}()
    re_model = get_random(model)
    re_names = get_re_names(re_model)
    re_syms = get_re_syms(re_model)
    for re in re_names
        for s in getfield(re_syms, re)
            s in fixed_set && push!(re_parents, s)
        end
    end

    ir = get_formulas_ir(get_formulas(model))
    formula_syms = Set{Symbol}(vcat(ir.var_syms, ir.prop_syms))
    formula_parents = Set([s for s in fixed_names if s in formula_syms])

    roles = Dict{Symbol, Symbol}()
    for n in fixed_names
        in_re = n in re_parents
        in_formula = n in formula_parents
        roles[n] = (in_re && in_formula) ? :Both :
            in_re ? :RE_distribution : :General_Outcome
    end
    return roles
end

@inline function _fq_role_label(role::Symbol)
    role == :Both && return "Both"
    role == :RE_distribution && return "RE distribution"
    return "General/Outcome"
end

_fq_chain_array(chain) = _chain_array3(chain)

function _fq_names_idx_map(names)
    idx_map = Dict{String, Int}()
    for (i, n) in enumerate(names)
        idx_map[string(n)] = i
    end
    return idx_map
end

function _fq_chain_idx_map(chain)
    return _fq_names_idx_map(MCMCChains.names(chain, :parameters))
end

function _fq_chain_values(arr, var_idx::Int, warmup::Int)
    n_iter = size(arr, 1)
    first_keep = clamp(warmup + 1, 1, n_iter)
    vals = vec(arr[first_keep:end, var_idx, :])
    isempty(vals) && error("No post-warmup MCMC draws available.")
    return Float64.(vals)
end

function _fq_value_from_lookup(v0, name::Symbol, spec::TransformSpec, lookup::Function)
    if v0 isa Number
        val = lookup(string(name))
        return val === nothing ? v0 : val
    end
    if (spec.kind == :expm || spec.kind == :lie) && v0 isa AbstractMatrix
        n = size(v0, 1)
        vv = Matrix{Float64}(undef, size(v0)...)
        for j in 1:n
            for i in 1:j
                key = string(name, "[", i, ",", j, "]")
                val = lookup(key)
                x = val === nothing ? Float64(v0[i, j]) : Float64(val)
                vv[i, j] = x
                vv[j, i] = x
            end
        end
        return vv
    end
    vv = similar(v0, Float64)
    for ci in CartesianIndices(v0)
        key = string(name, "[", join(Tuple(ci), ","), "]")
        val = lookup(key)
        vv[ci] = val === nothing ? Float64(v0[ci]) : Float64(val)
    end
    return vv
end

function _fq_fixed_point_estimate_from_lookup(
        fe::FixedEffects,
        constants::NamedTuple,
        lookup::Function
    )
    θu = deepcopy(get_θ0_untransformed(fe))
    spec_map = _spec_map(fe)
    for name in get_names(fe)
        if haskey(constants, name)
            setproperty!(θu, name, getfield(constants, name))
            continue
        end
        v0 = getproperty(θu, name)
        spec = spec_map[name]
        setproperty!(θu, name, _fq_value_from_lookup(v0, name, spec, lookup))
    end
    return _as_component_array(θu)
end

# Memoised name -> median lookup over a name/index map; `median_at(idx)` returns the
# median of the posterior draws for that column. Shared by the MCMC and VI paths.
function _fq_median_lookup(idx_map, median_at::F) where {F}
    med_cache = Dict{Int, Float64}()
    return key -> begin
        idx = _lookup_chain_index(idx_map, key)
        idx == 0 && return nothing
        if !haskey(med_cache, idx)
            med_cache[idx] = median_at(idx)
        end
        return med_cache[idx]
    end
end

function _fq_mcmc_fixed_point_estimate(res::FitResult, dm::DataModel)
    fe = get_fixed(get_model(dm))
    constants = _fit_kw(res, :constants, NamedTuple())
    chain = get_chain(res)
    arr = _fq_chain_array(chain)
    warmup = _uq_mcmc_warmup(res)
    idx_map = _fq_chain_idx_map(chain)
    lookup = _fq_median_lookup(
        idx_map, idx -> Float64(median(_fq_chain_values(arr, idx, warmup)))
    )
    return _fq_fixed_point_estimate_from_lookup(fe, constants, lookup)
end

function _fq_vi_fixed_point_estimate(res::FitResult, dm::DataModel; n_draws::Int = 1000)
    fe = get_fixed(get_model(dm))
    constants = _fit_kw(res, :constants, NamedTuple())
    n_draws >= 1 || error("n_draws must be >= 1.")
    draw_pack = sample_posterior(
        res; n_draws = n_draws, rng = Random.Xoshiro(0x4f13), return_names = true
    )
    draws = draw_pack.draws
    idx_map = _fq_names_idx_map(draw_pack.names)
    lookup = _fq_median_lookup(idx_map, idx -> Float64(median(@view draws[:, idx])))
    return _fq_fixed_point_estimate_from_lookup(fe, constants, lookup)
end

function _fq_fit_point_estimate(res::FitResult, dm::DataModel, scale::Symbol)
    # Route on the result the estimator produced: a posterior chain (MCMCResult/VIResult)
    # reports the point estimate from the chain, so a custom Bayesian method is first-class.
    if get_result(res) isa MCMCResult || get_result(res) isa VIResult
        θu = get_result(res) isa MCMCResult ? _fq_mcmc_fixed_point_estimate(res, dm) :
            _fq_vi_fixed_point_estimate(res, dm)
        return scale == :natural ? θu : get_transform(get_fixed(get_model(dm)))(θu)
    end
    return scale == :natural ? get_params(res; scale = :untransformed) :
        get_params(res; scale = :transformed)
end

function _fq_coordinate_layout(fe, θ, scale::Symbol; include_derived::Bool)
    flat_names = get_flat_names(fe)
    parent_names = _flat_parent_names(fe)
    se_mask = get_se_mask(fe)
    estimates = _coords_on_transformed_layout(fe, θ, get_names(fe); natural = (scale == :natural))
    length(estimates) == length(flat_names) ||
        error("Internal summary error: estimate layout mismatch.")
    if scale == :natural && include_derived
        flat_names = copy(flat_names)
        se_mask = copy(se_mask)
        specs = _spec_map(fe)
        params = get_params(fe)
        for name in get_names(fe)
            kind = specs[name].kind
            kind in (:stickbreak, :stickbreakrows) || continue
            value = getproperty(θ, name)
            derived = kind == :stickbreak ? (last(value),) : view(value, :, size(value, 2))
            # Match the appended coordinate names used by Wald UQ.
            for (i, estimate) in enumerate(derived)
                push!(flat_names, Symbol(name, "_", length(value) - length(derived) + i))
                push!(parent_names, name)
                push!(se_mask, getproperty(params, name).calculate_se)
                push!(estimates, estimate)
            end
        end
    end
    return (; flat_names, parent_names, se_mask, estimates)
end

# Shared fixed-effect layout (names, parent map, SE mask, roles, point estimates) used
# by both the fit-only and fit+UQ parameter tables.
function _fq_fit_layout(res::FitResult, dm::DataModel, scale::Symbol; include_derived::Bool = false)
    model = get_model(dm)
    fe = get_fixed(model)
    θ = _fq_fit_point_estimate(res, dm, scale)
    layout = _fq_coordinate_layout(fe, θ, scale; include_derived = include_derived)
    roles_by_parent = _fq_role_by_parent(model)
    return (; layout..., roles_by_parent)
end

function _fq_fit_parameter_rows(
        res::FitResult;
        scale::Symbol = :natural,
        include_non_se::Bool = false,
        dm::Union{Nothing, DataModel} = get_data_model(res)
    )
    dm === nothing && return (
        NamedTuple[], 0, 0,
        ["Parameter table unavailable: FitResult does not store DataModel."],
    )
    lay = _fq_fit_layout(res, dm, scale; include_derived = true)

    rows = NamedTuple[]
    for i in eachindex(lay.flat_names)
        if !include_non_se && !lay.se_mask[i]
            continue
        end
        role = get(lay.roles_by_parent, lay.parent_names[i], :General_Outcome)
        push!(
            rows,
            (;
                parameter = lay.flat_names[i],
                role = _fq_role_label(role),
                estimate = lay.estimates[i],
                calculate_se = lay.se_mask[i],
            )
        )
    end
    return (rows, length(lay.flat_names), count(identity, lay.se_mask), String[])
end

function _fq_re_stats_rows_from_df_nt(re_nt::NamedTuple)
    rows = NamedTuple[]
    for re in keys(re_nt)
        df = getfield(re_nt, re)
        cols = names(df)
        length(cols) <= 1 && continue
        n_comp = length(cols) - 1
        for c in cols[2:end]
            st = _descriptive_stats(df[!, c])
            push!(
                rows,
                (;
                    random_effect = string(re),
                    component = (n_comp == 1 ? "-" : string(c)),
                    n = st.n,
                    mean = st.mean,
                    sd = st.sd,
                    min = st.min,
                    q25 = st.q25,
                    median = st.median,
                    q75 = st.q75,
                    max = st.max,
                )
            )
        end
    end
    return rows
end

function _fq_parse_re_chain_name(s::String, re_set::Set{Symbol})
    for rx in (
            r"^(.+)_vals\[(\d+),\s*(\d+)\]$",
            r"^(.+)_vals\[(\d+)\]\[(\d+)\]$",
            r"^(.+)\[(\d+),\s*(\d+)\]$",
            r"^(.+)\[(\d+)\]\[(\d+)\]$",
        )
        m = match(rx, s)
        m === nothing && continue
        re = Symbol(m.captures[1])
        re in re_set || return nothing
        lvl = tryparse(Int, m.captures[2])
        dim = tryparse(Int, m.captures[3])
        (lvl === nothing || dim === nothing) && return nothing
        return (re, lvl, dim)
    end
    for rx in (
            r"^(.+)_vals\[(\d+)\]$",
            r"^(.+)\[(\d+)\]$",
        )
        m = match(rx, s)
        m === nothing && continue
        re = Symbol(m.captures[1])
        re in re_set || return nothing
        lvl = tryparse(Int, m.captures[2])
        lvl === nothing && return nothing
        return (re, lvl, 1)
    end
    return nothing
end

function _fq_re_rows_from_component_medians(
        by_key::Dict{
            Tuple{Symbol, Int}, Vector{Float64},
        }
    )
    rows = NamedTuple[]
    re_dims = Dict{Symbol, Set{Int}}()
    for (k, _) in by_key
        re, dim = k
        push!(get!(re_dims, re, Set{Int}()), dim)
    end
    for (k, vals) in sort(collect(by_key); by = x -> (string(first(x[1])), x[1][2]))
        re, dim = k
        st = _descriptive_stats(vals)
        has_single_component = length(get(re_dims, re, Set([dim]))) == 1
        push!(
            rows,
            (;
                random_effect = string(re),
                component = (has_single_component ? "-" : "dim$(dim)"),
                n = st.n,
                mean = st.mean,
                sd = st.sd,
                min = st.min,
                q25 = st.q25,
                median = st.median,
                q75 = st.q75,
                max = st.max,
            )
        )
    end
    return rows
end

# Group per-level posterior medians by (random effect, dim) from an iterable of
# (chain-name, index) pairs; `median_at(idx)` yields the median for that index.
function _fq_re_rows_from_named_medians(re_set, name_index_pairs, median_at::F) where {F}
    by_key = Dict{Tuple{Symbol, Int}, Vector{Float64}}()
    for (name, idx) in name_index_pairs
        parsed = _fq_parse_re_chain_name(name, re_set)
        parsed === nothing && continue
        re, _, dim = parsed
        push!(get!(by_key, (re, dim), Float64[]), median_at(idx))
    end
    return _fq_re_rows_from_component_medians(by_key)
end

function _fq_mcmc_random_effect_rows(res::FitResult, dm::DataModel)
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) && return NamedTuple[]
    re_set = Set(re_names)
    chain = get_chain(res)
    arr = _fq_chain_array(chain)
    warmup = _uq_mcmc_warmup(res)
    idx_map = _fq_chain_idx_map(chain)
    return _fq_re_rows_from_named_medians(
        re_set, pairs(idx_map), idx -> median(_fq_chain_values(arr, idx, warmup))
    )
end

function _fq_vi_random_effect_rows(res::FitResult, dm::DataModel; n_draws::Int = 1000)
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) && return NamedTuple[]
    re_set = Set(re_names)
    n_draws >= 1 || error("n_draws must be >= 1.")
    draw_pack = sample_posterior(
        res; n_draws = n_draws, rng = Random.Xoshiro(0x6a07), return_names = true
    )
    draws = draw_pack.draws
    return _fq_re_rows_from_named_medians(
        re_set, ((string(n), j) for (j, n) in enumerate(draw_pack.names)),
        j -> Float64(median(@view draws[:, j]))
    )
end

function _fq_random_effect_block(
        res::FitResult, dm::Union{Nothing, DataModel}; constants_re::NamedTuple = NamedTuple()
    )
    dm === nothing && return (
        "Random effects summary unavailable", NamedTuple[],
        ["Random-effects summary unavailable: FitResult does not store DataModel."],
    )
    if isempty(get_re_names(get_random(get_model(dm))))
        return ("Random effects summary", NamedTuple[], String[])
    end

    method = get_method(res)
    if get_result(res) isa MCMCResult
        rows = _fq_mcmc_random_effect_rows(res, dm)
        label = "Posterior random effects summary (chain medians across draws)"
        return (
            label, rows,
            isempty(rows) ? ["No random-effects chain coordinates detected."] : String[],
        )
    elseif get_result(res) isa VIResult
        rows = _fq_vi_random_effect_rows(res, dm)
        label = "Posterior random effects summary (VI posterior medians across draws)"
        return (
            label, rows,
            isempty(rows) ? ["No random-effects VI coordinates detected."] : String[],
        )
    end

    try
        re_nt = get_random_effects(
            dm, res; constants_re = constants_re, flatten = true, include_constants = false
        )
        rows = _fq_re_stats_rows_from_df_nt(re_nt)
        return ("Empirical Bayes random effects summary (across RE levels)", rows, String[])
    catch err
        return (
            "Empirical Bayes random effects summary unavailable",
            NamedTuple[],
            ["Random-effects summary unavailable for method $(nameof(typeof(method))): $(sprint(showerror, err))"],
        )
    end
end

"""
    summarize(res::FitResult; scale=:natural, include_non_se=false, constants_re=NamedTuple(), dm=get_data_model(res))

Summarize a fit's estimates, outcome coverage, and random effects. Pass the original
`DataModel` as `dm` if the fit was created with `store_data_model=false`.
"""
function summarize(
        res::FitResult;
        scale::Union{Symbol, AbstractString} = :natural,
        include_non_se::Bool = false,
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        dm::Union{Nothing, DataModel} = get_data_model(res)
    )
    constants_re = _as_namedtuple(constants_re)
    scale = _fq_scale_symbol(scale)
    method = get_method(res)
    # Inference kind follows the result the estimator produced (a posterior chain is Bayesian
    # regardless of the method type), falling back to the method for point-estimate results.
    inference = (get_result(res) isa MCMCResult || get_result(res) isa VIResult) ?
        :bayesian : _fq_inference_from_method(method)

    param_rows, n_total, n_eligible, notes1 = _fq_fit_parameter_rows(
        res; scale = scale, include_non_se = include_non_se, dm = dm
    )
    cov_rows, n_obs_total, n_missing_total, notes2 = _fq_try_outcome_coverage(dm)
    re_label, re_rows, notes3 = _fq_random_effect_block(res, dm; constants_re = constants_re)
    loglik, notes4 = _fq_try_loglikelihood(res, dm)

    notes = String[]
    append!(notes, notes1)
    append!(notes, notes2)
    append!(notes, notes3)
    append!(notes, notes4)

    return FitResultSummary(
        _method_symbol(get_method(res)),
        inference,
        scale,
        get_objective(res),
        get_converged(res),
        _fq_try_iterations(res),
        loglik,
        include_non_se,
        n_total,
        length(param_rows),
        n_eligible,
        param_rows,
        cov_rows,
        n_obs_total,
        n_missing_total,
        re_label,
        re_rows,
        notes
    )
end

# Shared UQResult invariant check: everything a summary row reads must be aligned with the
# parameter names for the requested scale, checked up front instead of failing (or silently
# truncating) deep inside row construction (#237).
function _fq_check_uq_invariants(uq::UQResult, scale::Symbol, names, est, ints, vcov, draws)
    n = length(names)
    length(est) == n || error(
        "UQResult is inconsistent on scale :$(scale): $(n) parameter names but " *
            "$(length(est)) estimates."
    )
    if ints !== nothing
        (length(ints.lower) == n && length(ints.upper) == n) || error(
            "UQResult is inconsistent on scale :$(scale): $(n) parameter names but " *
                "intervals of length $(length(ints.lower))/$(length(ints.upper))."
        )
    end
    if vcov !== nothing
        size(vcov) == (n, n) || error(
            "UQResult is inconsistent on scale :$(scale): $(n) parameter names but a " *
                "$(size(vcov, 1))x$(size(vcov, 2)) covariance matrix."
        )
    end
    if draws !== nothing
        size(draws, 2) == n || error(
            "UQResult is inconsistent on scale :$(scale): $(n) parameter names but draws " *
                "with $(size(draws, 2)) columns (draws are n_draws x n_params)."
        )
    end
    return nothing
end

function _fq_uq_base_vectors(uq::UQResult; scale::Symbol = :natural)
    names = get_uq_parameter_names(uq; scale = scale)
    est = get_uq_estimates(uq; scale = scale, as_component = false)
    ints = get_uq_intervals(uq; scale = scale, as_component = false)
    vcov = get_uq_vcov(uq; scale = scale)
    draws = get_uq_draws(uq; scale = scale)
    _fq_check_uq_invariants(uq, scale, names, est, ints, vcov, draws)
    se = nothing
    if vcov !== nothing
        se = [sqrt(max(vcov[i, i], 0.0)) for i in 1:size(vcov, 1)]
    elseif draws !== nothing
        # Draws are n_draws x n_params, so reduce over draws to get one SE per parameter.
        se = vec(std(draws; dims = 1, corrected = true))
    end
    se === nothing || length(se) == length(names) ||
        error("Internal summary error: $(length(se)) standard errors for $(length(names)) parameters.")
    return (names = names, est = est, ints = ints, se = se)
end

function _fq_uq_interval_label(uq::UQResult)
    inf = _fq_inference_from_uq(uq)
    return inf == :bayesian ? "CrI" : "CI"
end

function summarize(uq::UQResult; scale::Union{Symbol, AbstractString} = :natural)
    scale = _fq_scale_symbol(scale)
    inference = _fq_inference_from_uq(uq)
    base = _fq_uq_base_vectors(uq; scale = scale)
    level = base.ints === nothing ? nothing : base.ints.level
    interval_label = _fq_uq_interval_label(uq)

    rows = NamedTuple[]
    names = base.names
    for i in eachindex(names)
        se_i = base.se === nothing ? nothing : base.se[i]
        lo = base.ints === nothing ? nothing : base.ints.lower[i]
        hi = base.ints === nothing ? nothing : base.ints.upper[i]
        push!(
            rows,
            (;
                parameter = names[i],
                role = "Unknown",
                estimate = base.est[i],
                std_error = se_i,
                lower = lo,
                upper = hi,
                calculate_se = true,
            )
        )
    end

    return UQResultSummary(
        uq.backend,
        uq.source_method,
        inference,
        scale,
        nothing,
        level,
        interval_label,
        false,
        length(names),
        length(rows),
        length(rows),
        rows,
        NamedTuple[],
        nothing,
        nothing,
        "",
        NamedTuple[],
        String[]
    )
end

function _fq_chain_indices(fe::FixedEffects, names, posterior_names)
    chain_keys = _chain_keys_for_free(fe, get_names(fe))
    key_by_name = Dict(zip(get_flat_names(fe), chain_keys))
    idx_map = _fq_names_idx_map(posterior_names)
    indices = [_lookup_chain_index(idx_map, key_by_name[name]) for name in names]
    all(>(0), indices) || error("UQ result contains coordinates absent from the fit's posterior.")
    return indices
end

function _fq_check_chain_draws(res::FitResult, uq::UQResult, fe::FixedEffects, names, draws)
    chain = get_chain(res)
    indices = _fq_chain_indices(fe, names, MCMCChains.names(chain, :parameters))
    arr = _fq_chain_array(chain)
    warmup = get(uq.diagnostics, :warmup, _uq_mcmc_warmup(res))
    # UQ can use a different warmup and a random subset of the fit's draws.
    unmatched = Set(Tuple(row) for row in eachrow(draws))
    for c in axes(arr, 3), it in (warmup + 1):size(arr, 1)
        delete!(unmatched, Tuple(Float64(arr[it, j, c]) for j in indices))
        isempty(unmatched) && return nothing
    end
    error("UQ result contains draws absent from the fit's chain.")
end

function _fq_check_fit_uq(res::FitResult, uq::UQResult, dm::DataModel, scale::Symbol)
    method = get_method(res)
    (
        uq.source_method == _method_symbol(method) ||
            (method isa _SavedFittingMethod && uq.source_method == method.kind)
    ) ||
        error("UQ result was computed for a different fitting method.")

    fe = get_fixed(get_model(dm))
    # Chain UQ applies scalar transforms to individual draws before averaging.
    check_scale = uq.backend == :chain ? :natural : scale
    θ = get_params(res; scale = check_scale == :natural ? :untransformed : :transformed)
    layout = _fq_coordinate_layout(fe, θ, check_scale; include_derived = uq.backend != :chain)
    names = get_uq_parameter_names(uq; scale = check_scale)
    fit_idx = Dict(name => i for (i, name) in enumerate(layout.flat_names))
    unknown = filter(name -> !haskey(fit_idx, name), names)
    isempty(unknown) || error(
        "UQ result does not match the fit parameter layout on scale :$(check_scale): " *
            "$(unknown) are not fixed-effect coordinates of this fit."
    )
    # A refit's posterior is centred independently of the original point estimate.
    uq.backend == :mcmc_refit && return nothing
    estimates = get_uq_estimates(uq; scale = check_scale, as_component = false)
    draws = uq.backend == :chain ? get_uq_draws(uq; scale = check_scale) : nothing
    tolerances = fill(1.0e-8, length(names))
    if draws !== nothing
        if get_result(res) isa MCMCResult
            _fq_check_chain_draws(res, uq, fe, names, draws)
            return nothing
        elseif get_result(res) isa VIResult
            # The stored VI mean and the UQ mean use independent Monte Carlo samples.
            n_ref = 1000
            reference = sample_posterior(
                res; n_draws = n_ref, rng = Random.Xoshiro(0x4f13), return_names = true
            )
            indices = _fq_chain_indices(fe, names, reference.names)
            sd = vec(std(view(reference.draws, :, indices); dims = 1))
            tolerances .+= 6 .* sd .* sqrt(inv(size(draws, 1)) + inv(n_ref))
        end
    end
    for (i, name) in enumerate(names)
        fitted = layout.estimates[fit_idx[name]]
        isapprox(fitted, estimates[i]; atol = tolerances[i], rtol = 1.0e-6) ||
            error("UQ result estimate for $(name) does not match the fit on scale :$(check_scale).")
    end
    return nothing
end

function summarize(
        res::FitResult, uq::UQResult;
        scale::Union{Symbol, AbstractString} = :natural,
        include_non_se::Bool = false,
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple()
    )
    constants_re = _as_namedtuple(constants_re)
    scale = _fq_scale_symbol(scale)
    dm = get_data_model(res)
    dm === nothing && error("summarize(fit, uq) requires fit to store DataModel.")

    lay = _fq_fit_layout(res, dm, scale)
    flat_names = lay.flat_names
    parent_names = lay.parent_names
    se_mask = lay.se_mask
    roles_by_parent = lay.roles_by_parent
    fit_est = lay.estimates

    base = _fq_uq_base_vectors(uq; scale = scale)
    _fq_check_fit_uq(res, uq, dm, scale)
    uq_names = base.names
    uq_idx = Dict{Symbol, Int}((uq_names[i] => i) for i in eachindex(uq_names))
    align_notes = String[]
    # A UQ result from a different parameter layout must not be silently truncated. The one
    # legitimate extra is the Wald natural-scale stickbreak extension, which is reported.
    extra_idx = [i for i in eachindex(uq_names) if !(uq_names[i] in flat_names)]
    if !isempty(extra_idx)
        derived_ok = scale == :natural && uq.parameter_names_natural !== nothing
        derived_ok || error(
            "UQ result does not match the fit parameter layout on scale :$(scale): " *
                "$(uq_names[extra_idx]) are not fixed-effect coordinates of this fit."
        )
        push!(
            align_notes,
            "Derived natural-scale coordinates without a fit counterpart: " *
                "$(join(string.(uq_names[extra_idx]), ", "))."
        )
    end
    missing_uq = [
        flat_names[i] for i in eachindex(flat_names)
            if se_mask[i] && !haskey(uq_idx, flat_names[i])
    ]
    isempty(missing_uq) || push!(
        align_notes,
        "Reported without uncertainty (absent from the UQ result): " *
            "$(join(string.(missing_uq), ", "))."
    )
    missing_set = Set(missing_uq)
    inference = _fq_inference_from_uq(uq)
    interval_label = _fq_uq_interval_label(uq)
    level = base.ints === nothing ? nothing : base.ints.level

    rows = NamedTuple[]
    for i in eachindex(flat_names)
        name = flat_names[i]
        if !include_non_se && !se_mask[i]
            continue
        end
        role = _fq_role_label(get(roles_by_parent, parent_names[i], :General_Outcome))
        if haskey(uq_idx, name)
            j = uq_idx[name]
            se_i = base.se === nothing ? nothing : base.se[j]
            lo = base.ints === nothing ? nothing : base.ints.lower[j]
            hi = base.ints === nothing ? nothing : base.ints.upper[j]
            push!(
                rows,
                (;
                    parameter = name,
                    role = role,
                    estimate = base.est[j],
                    std_error = se_i,
                    lower = lo,
                    upper = hi,
                    calculate_se = se_mask[i],
                )
            )
        elseif include_non_se || name in missing_set
            push!(
                rows,
                (;
                    parameter = name,
                    role = role,
                    estimate = fit_est[i],
                    std_error = nothing,
                    lower = nothing,
                    upper = nothing,
                    calculate_se = se_mask[i],
                )
            )
        end
    end

    for j in extra_idx
        push!(
            rows,
            (;
                parameter = uq_names[j],
                role = "Derived (natural scale)",
                estimate = base.est[j],
                std_error = base.se === nothing ? nothing : base.se[j],
                lower = base.ints === nothing ? nothing : base.ints.lower[j],
                upper = base.ints === nothing ? nothing : base.ints.upper[j],
                calculate_se = true,
            )
        )
    end

    cov_rows, n_obs_total, n_missing_total, notes_cov = _fq_try_outcome_coverage(dm)
    re_label, re_rows, notes_re = _fq_random_effect_block(res, dm; constants_re = constants_re)
    notes = String[]
    append!(notes, align_notes)
    append!(notes, notes_cov)
    append!(notes, notes_re)

    return UQResultSummary(
        uq.backend,
        uq.source_method,
        inference,
        scale,
        get_objective(res),
        level,
        interval_label,
        include_non_se,
        length(flat_names) + length(extra_idx),
        length(rows),
        count(identity, se_mask),
        rows,
        cov_rows,
        n_obs_total,
        n_missing_total,
        re_label,
        re_rows,
        notes
    )
end

function _fq_print_parameter_table_fit(io::IO, rows::Vector{NamedTuple})
    println(io, "Parameter estimates")
    isempty(rows) && (println(io, "  (none)"); return)
    name_w = max(length("parameter"), maximum(length(string(r.parameter)) for r in rows))
    println(io, "  ", rpad("parameter", name_w), "  ", lpad("Estimate", 12))
    println(io, "  ", repeat("-", name_w + 14))
    for r in rows
        println(
            io, "  ", rpad(string(r.parameter), name_w),
            "  ", lpad(_fq_fmt_num(r.estimate), 12)
        )
    end
    return
end

function _fq_print_parameter_table_uq(
        io::IO, rows::Vector{NamedTuple}, interval_label::String, show_se::Bool
    )
    println(io, "Parameter uncertainty summary")
    isempty(rows) && (println(io, "  (none)"); return)
    name_w = max(length("parameter"), maximum(length(string(r.parameter)) for r in rows))
    return if show_se
        println(
            io, "  ", rpad("parameter", name_w), "  ",
            lpad("Estimate", 12), "  ", lpad("Std. Error", 12), "  ",
            lpad("$(interval_label) Lower", 12), "  ", lpad("$(interval_label) Upper", 12)
        )
        println(io, "  ", repeat("-", name_w + 56))
        for r in rows
            println(
                io, "  ", rpad(string(r.parameter), name_w), "  ",
                lpad(_fq_fmt_num(r.estimate), 12), "  ", lpad(_fq_fmt_num(r.std_error), 12), "  ",
                lpad(_fq_fmt_num(r.lower), 12), "  ", lpad(_fq_fmt_num(r.upper), 12)
            )
        end
    else
        println(
            io, "  ", rpad("parameter", name_w), "  ",
            lpad("Estimate", 12), "  ", lpad("$(interval_label) Lower", 12),
            "  ", lpad("$(interval_label) Upper", 12)
        )
        println(io, "  ", repeat("-", name_w + 42))
        for r in rows
            println(
                io, "  ", rpad(string(r.parameter), name_w), "  ",
                lpad(_fq_fmt_num(r.estimate), 12), "  ",
                lpad(_fq_fmt_num(r.lower), 12), "  ", lpad(_fq_fmt_num(r.upper), 12)
            )
        end
    end
end

function _fq_print_coverage_table(
        io::IO, rows::Vector{NamedTuple}, n_obs_total, n_missing_total
    )
    println(io, "Outcome data coverage")
    isempty(rows) && (println(io, "  (none)"); return)
    name_w = max(length("outcome"), maximum(length(string(r.outcome)) for r in rows))
    println(
        io, "  ", rpad("outcome", name_w), "  ",
        lpad("n_obs", 10), "  ", lpad("n_missing", 10), "  ", lpad("unit", 12)
    )
    println(io, "  ", repeat("-", name_w + 38))
    for r in rows
        println(
            io, "  ", rpad(string(r.outcome), name_w), "  ",
            lpad(string(r.n_obs), 10), "  ", lpad(string(r.n_missing), 10),
            "  ", lpad(string(get(r, :unit, :row)), 12)
        )
    end
    return println(
        io, "  ", rpad("TOTAL", name_w), "  ", lpad(string(n_obs_total), 10),
        "  ", lpad(string(n_missing_total), 10), "  ", lpad("", 12)
    )
end

function _fq_print_re_table(io::IO, label::String, rows::Vector{NamedTuple})
    println(io, label)
    isempty(rows) && (println(io, "  (none)"); return)
    re_w = max(
        length("random effect"), maximum(length(string(r.random_effect)) for r in rows)
    )
    show_component = any(r -> string(r.component) != "-", rows)
    return if show_component
        cmp_w = max(length("component"), maximum(length(string(r.component)) for r in rows))
        println(
            io, "  ", rpad("random effect", re_w), "  ", rpad("component", cmp_w), "  ",
            lpad("n", 6), "  ", lpad("mean", 12), "  ", lpad("sd", 12), "  ",
            lpad("q25", 12), "  ", lpad("median", 12), "  ", lpad("q75", 12)
        )
        println(io, "  ", repeat("-", re_w + cmp_w + 76))
        for r in rows
            println(
                io, "  ", rpad(string(r.random_effect), re_w),
                "  ", rpad(string(r.component), cmp_w), "  ",
                lpad(string(r.n), 6), "  ",
                lpad(_fq_fmt_num(r.mean), 12), "  ",
                lpad(_fq_fmt_num(r.sd), 12), "  ",
                lpad(_fq_fmt_num(r.q25), 12), "  ",
                lpad(_fq_fmt_num(r.median), 12), "  ",
                lpad(_fq_fmt_num(r.q75), 12)
            )
        end
    else
        println(
            io, "  ", rpad("random effect", re_w), "  ",
            lpad("n", 6), "  ", lpad("mean", 12), "  ", lpad("sd", 12), "  ",
            lpad("q25", 12), "  ", lpad("median", 12), "  ", lpad("q75", 12)
        )
        println(io, "  ", repeat("-", re_w + 62))
        for r in rows
            println(
                io, "  ", rpad(string(r.random_effect), re_w), "  ",
                lpad(string(r.n), 6), "  ",
                lpad(_fq_fmt_num(r.mean), 12), "  ",
                lpad(_fq_fmt_num(r.sd), 12), "  ",
                lpad(_fq_fmt_num(r.q25), 12), "  ",
                lpad(_fq_fmt_num(r.median), 12), "  ",
                lpad(_fq_fmt_num(r.q75), 12)
            )
        end
    end
end

Base.show(io::IO, s::FitResultSummary) = show(io, MIME"text/plain"(), s)
Base.show(io::IO, s::UQResultSummary) = show(io, MIME"text/plain"(), s)

function Base.show(io::IO, ::MIME"text/plain", s::FitResultSummary)
    println(io, "FitResultSummary")
    println(io, repeat("═", 96))
    _print_key_values(
        io,
        "Overview",
        [
            "method" => s.method,
            "inference" => s.inference,
            "scale" => s.scale,
            "objective" => _fq_fmt_objective(s.objective),
            "converged" => s.converged isa Union{Nothing, Missing} ? "not tracked" : s.converged,
            "iterations" => s.iterations isa Union{Nothing, Missing} ? "not tracked" : s.iterations,
            "parameters shown (reported / total)" => "$(s.n_parameters_reported) / $(s.n_parameters_total)",
        ]
    )
    println(io)
    _fq_print_parameter_table_fit(io, s.parameter_rows)
    println(io)
    _fq_print_coverage_table(io, s.coverage_rows, s.n_obs_total, s.n_missing_total)
    if !isempty(s.random_effect_rows)
        println(io)
        _fq_print_re_table(io, s.random_effect_label, s.random_effect_rows)
    end
    return if !isempty(s.notes)
        println(io)
        _print_key_values(
            io, "Notes", [string("note ", i) => s.notes[i] for i in eachindex(s.notes)]
        )
    end
end

function Base.show(io::IO, ::MIME"text/plain", s::UQResultSummary)
    println(io, "UQResultSummary")
    println(io, repeat("═", 96))
    show_se = s.inference != :bayesian
    level_str = s.level === nothing ? "-" : _fq_fmt_num(s.level)
    _print_key_values(
        io,
        "Overview",
        [
            "backend" => s.backend,
            "source_method" => s.source_method,
            "inference" => s.inference,
            "scale" => s.scale,
            "objective" => _fq_fmt_objective(s.objective),
            "interval level" => level_str,
            "parameters shown (reported / total)" => "$(s.n_parameters_reported) / $(s.n_parameters_total)",
        ]
    )
    println(io)
    _fq_print_parameter_table_uq(io, s.parameter_rows, s.interval_label, show_se)
    show_cov = !isempty(s.coverage_rows) || s.n_obs_total !== nothing ||
        s.n_missing_total !== nothing
    if show_cov
        println(io)
        _fq_print_coverage_table(io, s.coverage_rows, s.n_obs_total, s.n_missing_total)
    end
    if !isempty(s.random_effect_rows)
        println(io)
        _fq_print_re_table(io, s.random_effect_label, s.random_effect_rows)
    end
    return if !isempty(s.notes)
        println(io)
        _print_key_values(
            io, "Notes", [string("note ", i) => s.notes[i] for i in eachindex(s.notes)]
        )
    end
end
