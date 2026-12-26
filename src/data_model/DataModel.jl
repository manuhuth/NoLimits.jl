export DataModel
export get_model
export get_df
export get_individuals
export get_individual
export get_covariates
export get_batches
export get_batch_ids
export get_primary_id
export get_row_groups
export get_re_group_info
export get_re_indices
export get_closed_form_plan
export get_time_col
export get_obs_cols
export get_evid_col
export get_weights
export get_likelihood_weights
export get_t0
export get_series
export get_const_cov
export get_callbacks
export get_tspan
export get_saveat
export get_obs
export get_vary
export get_dyn

using DataInterpolations
using DiffEqCallbacks
using SciMLBase
using Distributions
using Random

"""
    DataModelConfig{S, T}

Configuration struct for a [`DataModel`](@ref), storing column names, serialization
algorithm, save-time mode, and the integration start time.

# Fields
- `primary_id::Symbol`: primary individual-grouping column.
- `time_col::Symbol`: time column name.
- `evid_col::Union{Nothing, Symbol}`: EVID column name, or `nothing` for non-PKPD data.
- `amt_col::Symbol`: AMT column name (used when `evid_col` is set).
- `rate_col::Symbol`: RATE column name (used when `evid_col` is set).
- `ss_col`, `ii_col`, `addl_col`: SS, II and ADDL column names, or `nothing`.
- `cmt_col::Symbol`: CMT column name (used when `evid_col` is set).
- `obs_cols::Vector{Symbol}`: observation outcome column names.
- `serialization::S`: SciML ensemble algorithm (e.g. `EnsembleSerial()`, `EnsembleThreads()`).
- `saveat_mode::Symbol`: `:dense` or `:saveat` (resolved from `:auto` at construction time).
- `t0::T`: integration start time, or `nothing` to start at each individual's first data time.
- `weights_col::Union{Nothing, Symbol}`: batch weight column (`weights`), or `nothing`.
"""
struct DataModelConfig{S, T}
    primary_id::Symbol
    time_col::Symbol
    evid_col::Union{Nothing, Symbol}
    amt_col::Symbol
    rate_col::Symbol
    cmt_col::Symbol
    ss_col::Union{Nothing, Symbol}
    ii_col::Union{Nothing, Symbol}
    addl_col::Union{Nothing, Symbol}
    obs_cols::Vector{Symbol}
    serialization::S
    saveat_mode::Symbol
    t0::T
    weights_col::Union{Nothing, Symbol}
end

struct RowGroups{R, O}
    rows::R
    obs_rows::O
end

struct LaplaceREIndex{L, M}
    levels::L
    level_to_index::M
end

# Known correlation between the levels of a random effect (`re_correlation` of the DataModel):
# inv(K) - I and log det K for the levels in the data, in their order, and the user's input.
struct _RECorrelation
    K1::Matrix{Float64}
    ld::Float64
    levels::Vector
    K::Matrix{Float64}
end

struct LaplaceRECache{N, D, S, I, X, TMP, TMPS, ROW, C}
    re_names::N
    dims::D
    is_scalar::S
    ind_level_ids::I
    re_index::X
    # Pre-computed Float64 ComponentArray template for fast η_ind construction.
    # Concrete-typed (via TMP) so that `ComponentArray(vals, getaxes(eta_template))`
    # is type-stable for any element type T.
    # `nothing` (TMP=Nothing) for the rare heterogeneous case (individuals with
    # different numbers of RE levels per RE group).
    eta_template::TMP
    # Heterogeneous case only: one template per individual, shared between individuals
    # with the same level counts (#582). `nothing` when `eta_template` is set.
    eta_templates::TMPS
    # One level per RE group: the η of a single row, whatever the level counts (#582).
    row_template::ROW
    # Dict of `_RECorrelation` by random effect, or `nothing`; a type parameter so models
    # without `re_correlation` compile to the code without it.
    re_corr::C
end

struct REIndividualRowIndex{LA, LO, PA, PO}
    level_ids_all::LA
    level_ids_obs::LO
    unique_pos_all::PA
    unique_pos_obs::PO
end

struct REGroupInfo{V, I, II, R, L}
    values::V
    index_by_row::I
    index_by_individual::II
    representative_row_by_level::R
    laplace_cache::L
end

"""
    PairingInfo

Stores the batch grouping of individuals derived by transitive union-find across
all random-effect grouping columns. Individuals that share any random-effect level
are placed in the same batch.

# Fields
- `batch_ids::Vector{Int}`: batch index for each individual (length = number of individuals).
- `batches::Vector{Vector{Int}}`: list of individual-index vectors, one per batch.
"""
struct PairingInfo
    batch_ids::Vector{Int}
    batches::Vector{Vector{Int}}
end

struct IndividualSeries{O, V, D}
    obs::O
    vary::V
    dyn::D
end

# Mutable: a `Vector{Individual}` then holds references, so indexing it never copies a mixed
# pointer/bits struct to the stack, which Enzyme cannot type (#432).
mutable struct Individual{S, C, CB, TS, RG, SA}
    series::S
    const_cov::C
    callbacks::CB
    tspan::TS
    re_groups::RG
    saveat::SA
    # Dynamic-covariate knot times inside `tspan` if the DE reads one (#309), and the numbers that
    # its equations compare with `t`.
    tstops::Vector{Float64}
    # Change times of the stepwise covariates in the DE: the closed form reads its matrix there again.
    knots::Vector{Float64}
end

# A steady-state dose: interval, flat compartment, amount and rate (0: bolus), and the flat states
# that an equation reads (the others can be sums without a steady state).
struct _SSDose
    ii::Float64
    cmt::Int
    amt::Float64
    rate::Float64
    read::Vector{Bool}
end

# The steady-state doses of one individual. The states before the `later` ones are solved ahead of
# the integration: per dose the states and a flag (1: set, 0: a sum that keeps its value). They sit
# at the end of the flat solve parameters, or in `states` for solves with other parameters.
struct _SSDoses
    start::Union{Nothing, _SSDose}      # at the integration start
    later::Vector{_SSDose}
    times::Vector{Float64}              # of `later`
    states::Vector{Float64}
end

struct EventCallbacks{C, R, RS, B, S}
    callback::C
    infusion_rates::R
    init_infusion_rates::R
    init_resets::RS
    init_bolus::B
    # All times at which the callback fires (infusion starts, stops, bolus, reset).
    # Used by the plotting layer to ensure the dense time grid includes these times
    # so that short infusions are not missed when tspan >> infusion duration.
    all_times::Vector{Float64}
    # Per-event-time schedules keyed by event time. The numerical path replays them
    # through the callback closure; the closed-form path reads them directly to build
    # event-free segments (bolus/reset state jumps, infusion folded into the forcing).
    bolus_by_time::Dict{Float64, Vector{Float64}}
    reset_by_time::Dict{Float64, Vector{Tuple{Int, Float64}}}
    rate_delta_by_time::Dict{Float64, Vector{Float64}}
    ss::S
end

# Whether the right-hand side or a signal reads t other than as a state or signal argument.
function _de_reads_time(de)
    names = vcat(get_de_states(de), get_de_signals(de))
    reads(ex) = ex === :t || ex === :ξ || (
        ex isa Expr && !(
            ex.head === :call && length(ex.args) == 2 && ex.args[1] in names &&
                ex.args[2] in (:t, :ξ)
        ) && any(reads, ex.args)
    )
    return any(line -> reads(last(line.args)), get_de_lines(de))
end

@inline get_callback(e::EventCallbacks) = e.callback
_has_ss(events) = events !== nothing && events.ss !== nothing
@inline get_infusion_rates(e::EventCallbacks) = e.infusion_rates
@inline get_init_infusion_rates(e::EventCallbacks) = e.init_infusion_rates
@inline get_init_resets(e::EventCallbacks) = e.init_resets
@inline get_init_bolus(e::EventCallbacks) = e.init_bolus
@inline get_all_times(e::EventCallbacks) = e.all_times
@inline get_bolus_by_time(e::EventCallbacks) = e.bolus_by_time
@inline get_reset_by_time(e::EventCallbacks) = e.reset_by_time
@inline get_rate_delta_by_time(e::EventCallbacks) = e.rate_delta_by_time

_cf_f64keys(d) = Dict{Float64, valtype(d)}(Float64(k) => v for (k, v) in d)

# The large by-value members of a DataModel behind one pointer. An immutable DataModel
# holding them inline is ~1 kB and was copied into every closure, functor and dynamic-call
# box that captured it (#529). Equality is unchanged: copies of a DataModel share the holder.
# `id_hashes[i]`: stable hash of individual i's ID label (`_id_label_hash`), the key of its
# random streams (#532).
mutable struct _DataModelPayload{M, P, C, G, R}
    const model::M
    const pairing::P
    const config::C
    const row_groups::G
    const re_group_info::R
    const id_hashes::Vector{UInt64}
end

# FNV-1a (64 bit) of the label's string form: fixed by its definition, unlike `Base.hash`,
# which may change between Julia versions.
const _FNV_OFFSET = 0xcbf29ce484222325
const _FNV_PRIME = 0x00000100000001b3
@inline _fnv1a(h::UInt64, x::UInt8) = (h ⊻ x) * _FNV_PRIME
function _fnv1a(h::UInt64, x::UInt64)
    for k in 0:7
        h = _fnv1a(h, (x >> (8 * k)) % UInt8)
    end
    return h
end
function _fnv1a(h::UInt64, s::String)
    for c in codeunits(s)
        h = _fnv1a(h, c)
    end
    return h
end
# `String`: `string` keeps other string types (SubString, InlineStrings from CSV) as they are
_id_label_hash(label) = _fnv1a(_FNV_OFFSET, String(string(label)))

# Label hashes in individual (index) order.
function _id_label_hashes(id_index::AbstractDict)
    out = Vector{UInt64}(undef, length(id_index))
    for (label, i) in id_index
        out[i] = _id_label_hash(label)
    end
    return out
end

"""
    DataModel{M, D, I, P, C, K, G, R, W}

Top-level struct pairing a [`Model`](@ref) with a dataset. Produced by the
[`DataModel`](@ref) constructor and passed to [`fit_model`](@ref) and plotting functions.

Use accessor functions rather than accessing fields directly:
[`get_model`](@ref), [`get_df`](@ref), [`get_individuals`](@ref),
[`get_individual`](@ref), [`get_batches`](@ref), [`get_batch_ids`](@ref),
[`get_primary_id`](@ref), [`get_row_groups`](@ref), [`get_re_group_info`](@ref),
[`get_re_indices`](@ref).
"""
struct DataModel{M, D, I, P, C, K, G, R, W}
    # `model`, `pairing`, `config`, `row_groups`, `re_group_info`, read as `dm.model`, ...
    payload::_DataModelPayload{M, P, C, G, R}
    df::D
    individuals::I
    id_index::K
    # Per-individual batch weights (`weights`), or `nothing` (unweighted).
    weights::Union{Nothing, Vector{Float64}}
    # Per-individual conditional-likelihood weights (`_LikWeights`), or `nothing`. A type
    # parameter so the unweighted likelihood compiles to the unweighted code.
    likelihood_weights::W
    # Lazily-computed closed-form eligibility (see `get_closed_form_plan`). Mutable
    # cache slot only; the DataModel is otherwise immutable.
    closed_form_plan::Base.RefValue{Union{Nothing, ClosedFormPlan}}
    # Lazily probed ODE state layout (see `_dm_state_layout`); `missing` = not yet probed.
    state_layout::Base.RefValue{Any}
    # Whether the default ODE solver skips `Tsit5` (see `_ode_stiff_at_start`); `missing` = not yet probed.
    ode_stiff::Base.RefValue{Any}
end

function DataModel(
        model, df, individuals, pairing, config, id_index, row_groups, re_group_info,
        weights, likelihood_weights, closed_form_plan, state_layout, ode_stiff
    )
    return DataModel(
        _DataModelPayload(
            model, pairing, config, row_groups, re_group_info, _id_label_hashes(id_index)
        ), df,
        individuals, id_index, weights, likelihood_weights, closed_form_plan, state_layout, ode_stiff
    )
end

@inline function Base.getproperty(dm::DataModel, s::Symbol)
    (
        s === :model || s === :pairing || s === :config || s === :row_groups ||
            s === :re_group_info
    ) && return getfield(getfield(dm, :payload), s)
    return getfield(dm, s)
end
Base.propertynames(::DataModel) = (
    :model, :df, :individuals, :pairing, :config, :id_index, :row_groups, :re_group_info,
    :weights, :likelihood_weights, :closed_form_plan, :state_layout, :ode_stiff,
)

function _nl_datamodel_show_line(dm::DataModel)
    n_individuals = length(dm.individuals)
    n_rows = size(dm.df, 1)
    model_type = dm.model.de.de === nothing ? :non_ode : :ode
    re_names = get_re_names(dm.model.random.random)
    outcomes = dm.config.obs_cols
    return "DataModel(n_individuals=$(n_individuals), n_rows=$(n_rows), model_type=$(model_type), primary_id=$(repr(dm.config.primary_id)), time_col=$(repr(dm.config.time_col)), n_random_effects=$(length(re_names)), outcomes=$(_nl_short_join_symbols(outcomes)))"
end

Base.show(io::IO, dm::DataModel) = print(io, _nl_datamodel_show_line(dm))
function Base.show(io::IO, ::MIME"text/plain", dm::DataModel)
    return print(io, _nl_datamodel_show_line(dm))
end

mutable struct UnionFind
    parent::Vector{Int}
    size::Vector{Int}
end

UnionFind(n::Int) = UnionFind(collect(1:n), ones(Int, n))

function _uf_find(uf::UnionFind, x::Int)
    p = uf.parent[x]
    if p != x
        uf.parent[x] = _uf_find(uf, p)
    end
    return uf.parent[x]
end

function _uf_union!(uf::UnionFind, a::Int, b::Int)
    ra = _uf_find(uf, a)
    rb = _uf_find(uf, b)
    ra == rb && return
    if uf.size[ra] < uf.size[rb]
        ra, rb = rb, ra
    end
    uf.parent[rb] = ra
    return uf.size[ra] += uf.size[rb]
end

function _get_col(df, name::Symbol)
    return getproperty(df, name)
end

# Row numbers valid for every column of the frame (see _check_constant_within_group).
_row_indices(col) = Base.OneTo(length(col))

function _require_cols(df, cols::Vector{Symbol})
    for c in cols
        hasproperty(df, c) ||
            error("DataModel expects column $(c). Add it or change constructor keyword arguments.")
    end
    return
end

function _require_col(df, col::Symbol, label::AbstractString)
    return hasproperty(df, col) ||
        error("DataModel requires $(label) column $(col) in the DataFrame. Provide it or override the corresponding keyword.")
end

function _check_missing(col, name::Symbol)
    return any(ismissing, col) &&
        error("Column $(name) contains missing values. Remove/replace missings before constructing DataModel.")
end

# Non-finite entries in a numeric column silently turn the whole likelihood into
# `Inf`/`NaN` many layers later, so they are rejected where the row number is still known.
# Value-based, not eltype-based: an `Any`-eltype outcome column can hold numeric NaN/Inf
# next to legitimate non-numeric values, which an eltype guard waved through.
# Multivariate outcomes/covariates store a container per cell, so the scan recurses;
# a nested NaN otherwise only surfaces as an `Inf` objective mid-fit (#249).
_nonfinite(x) = x isa Real ? !isfinite(x) : x isa AbstractArray ? any(_nonfinite, x) : false
# Array cells shared between rows are scanned once (#713).
_nonfinite_once(x, seen) = x isa AbstractArray ? (x in seen ? false : (push!(seen, x); _nonfinite(x))) : _nonfinite(x)

function _check_finite(col, name::Symbol)
    seen = Base.IdSet{Any}()
    bad = findfirst(x -> _nonfinite_once(x, seen), col)
    bad === nothing && return nothing
    error("Column $(name) contains the non-finite value $(col[bad]) in row $(bad). Remove or replace non-finite values before constructing DataModel.")
end

# Same check restricted to `rows`, reporting the row number of the frame.
function _check_finite(col, name::Symbol, rows::AbstractVector{<:Integer})
    seen = Base.IdSet{Any}()
    bad = findfirst(r -> _nonfinite_once(col[r], seen), rows)
    bad === nothing && return nothing
    r = rows[bad]
    error("Column $(name) contains the non-finite value $(col[r]) in row $(r). Remove or replace non-finite values before constructing DataModel.")
end

# An observation is missing when it is `missing` or a container whose components all are.
# A partially observed array cell becomes a `_MaskedCell`: distributions that support it
# score the observed elements, others refuse it at evaluation (see `_observed_dist`).
@inline _obs_is_missing(y) = y === missing
@inline function _obs_is_missing(y::AbstractArray)
    Missing <: eltype(y) || return false
    return all(ismissing, y)
end

# An array outcome cell with `missing` elements (#719), prepared once at construction:
# concrete values (zero where missing), the observed linear indices and their values.
# Indexing returns `missing` where unobserved, so generic consumers see the original cell.
struct _MaskedCell{T, N, A <: AbstractArray{T, N}} <: AbstractArray{Union{Missing, T}, N}
    vals::A
    observed::BitArray{N}
    idx::Vector{Int}
    obsvals::Vector{T}
end
function _MaskedCell(y::AbstractArray)
    S = nonmissingtype(eltype(y))
    V = isconcretetype(S) ? S : Float64
    observed = BitArray(!ismissing(v) for v in y)
    vals = map(v -> ismissing(v) ? zero(V) : convert(V, v), y)
    idx = findall(vec(observed))
    return _MaskedCell(vals, observed, idx, vals[idx])
end
Base.size(c::_MaskedCell) = size(c.vals)
Base.IndexStyle(::Type{<:_MaskedCell}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(c::_MaskedCell, i::Int) = c.observed[i] ? c.vals[i] : missing
@inline _obs_is_missing(y::_MaskedCell) = isempty(y.idx)

# Narrow a `Union{Missing,T}` cell to plain `T` only when it truly has no missing
# component -- some outcomes (e.g. HMM emissions) define their own `logpdf` over a
# partially observed vector and decompose it component-wise; a distribution without such
# a method throws its own (loud) `MethodError` on the un-narrowed `Union` eltype rather
# than silently producing `Inf`/`NaN`.
@inline _narrow_if_observed(y) = y
@inline function _narrow_if_observed(y::AbstractArray)
    (Missing <: eltype(y) && !any(ismissing, y)) || return y
    return convert(AbstractArray{nonmissingtype(eltype(y))}, y)
end

function _validate_re_group_columns(model, df)
    re_groups = get_re_groups(model.random.random)
    for re in get_re_names(model.random.random)
        col = getfield(re_groups, re)
        hasproperty(df, col) ||
            error("RandomEffect $(re) is grouped by column $(col), which is not present in the DataFrame. Add the column or change `column=` in @randomEffects.")
    end
    return nothing
end

# Row order matters for sequential (HMM) outcomes and duplicate timepoints double-count
# an observation, so both are surfaced -- as warnings, since neither is always a mistake.
function _warn_time_layout(df, config::DataModelConfig)
    ids = _get_col(df, config.primary_id)
    tvals = _get_col(df, config.time_col)
    # Only observation rows can be double-counted; event rows carry no likelihood term.
    evid = (config.evid_col !== nothing && hasproperty(df, config.evid_col)) ?
        _get_col(df, config.evid_col) : nothing
    unsorted = String[]
    dups = String[]
    groups = _group_row_indices(ids)
    # Data order, so the listed IDs are the first offending ones.
    for id in unique(ids)
        rows = groups[id]
        ts = tvals[rows]
        issorted(ts) || push!(unsorted, string(id))
        obs_rows = evid === nothing ? rows : filter(r -> isequal(evid[r], 0), rows)
        # Per outcome over its non-missing rows: long-format multi-outcome data repeats
        # times without observing any outcome twice.
        cols = [c for c in config.obs_cols if hasproperty(df, c)]
        dup = isempty(cols) ? !allunique(tvals[obs_rows]) : any(cols) do c
                col = _get_col(df, c)
                !allunique(tvals[filter(r -> !ismissing(col[r]), obs_rows)])
        end
        dup && push!(dups, string(id))
    end
    isempty(unsorted) ||
        @warn "Rows are not sorted by $(config.time_col) within $(config.primary_id) $(join(string.(unsorted[1:min(end, 5)]), ", ")). Sequential outcomes (HMMs) are interpreted in row order."
    isempty(dups) ||
        @warn "Duplicate $(config.time_col) values within $(config.primary_id) $(join(string.(dups[1:min(end, 5)]), ", ")). Repeated timepoints are counted as independent observations in the likelihood."
    return nothing
end

# NONMEM tables code further doses in ADDL and SS (with the interval II). Without the keywords no
# event would be built for them. Some tables fill SS with 99 (and II = 0) on ordinary rows.
function _check_dose_codes(model, df, evt_idx, config)
    cols = Dict(uppercase(string(c)) => c for c in propertynames(df) if !_is_covariate_column(model, c))
    # A column with "." on the other rows is read as text.
    number(v) = v isa AbstractString ? something(tryparse(Float64, v), missing) : v
    coded(name, test) = haskey(cols, name) ?
        [v isa Real && test(v) for v in number.(_get_col(df, cols[name])[evt_idx])] : falses(length(evt_idx))
    addl = config.addl_col === nothing && any(coded("ADDL", >(0)))
    ss = config.ss_col === nothing && any(coded("SS", in((1, 2))) .& coded("II", >(0)))
    (addl || ss) &&
        error("Some event rows have ADDL > 0 or SS = 1 with II > 0, but no keyword names these columns. Pass them to DataModel (ss_col = :SS, ii_col = :II, addl_col = :ADDL), or remove the columns if every dose already has a row of its own.")
    return nothing
end

function _group_row_indices(ids)
    out = Dict{Any, Vector{Int}}()
    for (i, id) in enumerate(ids)
        push!(get!(out, id, Int[]), i)
    end
    return out
end

# True when at least one outcome value is observed on a non-event row.
function _has_observations(df, config::DataModelConfig)
    obs_rows = config.evid_col === nothing ? Colon() :
        findall(==(0), _get_col(df, config.evid_col))
    return any(c -> any(!_obs_is_missing, _get_col(df, c)[obs_rows]), config.obs_cols)
end

_has_observations(dm) = _has_observations(get_df(dm), dm.config)

@light function _validate_schema(model, df, config::DataModelConfig)
    _require_col(df, config.primary_id, "primary id")
    _require_col(df, config.time_col, "time")
    _require_cols(df, config.obs_cols)
    _validate_re_group_columns(model, df)

    nrow(df) == 0 &&
        error("DataModel received a DataFrame with 0 rows. At least one observation is required.")

    if config.ss_col !== nothing || config.addl_col !== nothing
        config.evid_col === nothing && error("ss_col and addl_col need evid_col.")
        config.ii_col === nothing && error("ss_col and addl_col need ii_col (the dosing interval).")
        for c in (config.ss_col, config.ii_col, config.addl_col)
            c === nothing || _require_col(df, c, "dosing")
        end
    end

    # Every declared covariate needs its backing column: an absent one otherwise
    # surfaces as a raw DataFrames error from whichever later `_get_col` hits it (#315).
    for name in model.covariates.covariates.names
        p = getfield(model.covariates.covariates.params, name)
        for c in _covariate_data_columns(p)
            hasproperty(df, c) ||
                error("Covariate $(name) is declared as $(nameof(typeof(p))) with column $(c), but $(c) is not present in the DataFrame.")
        end
        for grp in _constant_on_of(p)
            hasproperty(df, grp) ||
                throw(ArgumentError("Constant covariate $(name) is declared with constant_on = $(repr(grp)), but $(grp) is not a column of the DataFrame. Add the column or change `constant_on`."))
        end
    end

    _check_missing(_get_col(df, config.time_col), config.time_col)
    _check_missing(_get_col(df, config.primary_id), config.primary_id)
    tcol = _get_col(df, config.time_col)
    nonmissingtype(eltype(tcol)) <: Real ||
        error("Time column $(config.time_col) must contain numeric values, got eltype $(eltype(tcol)).")
    _check_finite(tcol, config.time_col)
    for c in config.obs_cols
        _check_finite(_get_col(df, c), c)
    end
    # Varying covariates enter only through observation rows (as for their missing
    # check); constant and dynamic covariates are checked on all rows (#536).
    obs_idx = (config.evid_col !== nothing && hasproperty(df, config.evid_col)) ?
        findall(isequal(0), _get_col(df, config.evid_col)) : nothing
    for name in model.covariates.covariates.names
        p = getfield(model.covariates.covariates.params, name)
        for c in _covariate_data_columns(p)
            hasproperty(df, c) || continue
            if obs_idx !== nothing && (p isa Covariate || p isa CovariateVector)
                _check_finite(_get_col(df, c), c, obs_idx)
            else
                _check_finite(_get_col(df, c), c)
            end
        end
    end
    _warn_time_layout(df, config)

    if config.evid_col !== nothing
        _require_col(df, config.evid_col, "EVID")
        _require_col(df, config.amt_col, "AMT")
        _require_col(df, config.rate_col, "RATE")
        _require_col(df, config.cmt_col, "CMT")
        _check_missing(_get_col(df, config.evid_col), config.evid_col)
        evid = _get_col(df, config.evid_col)
        # EVID must be numeric and finite; the value 0 marks an observation and any other
        # (finite) code marks an event, so nonzero event codes stay legal.
        all(x -> x isa Real, evid) ||
            error("Column $(config.evid_col) must contain numeric event codes (0 = observation, nonzero = event).")
        _check_finite(evid, config.evid_col)
        evt_idx = findall(!=(0), evid)
        if !isempty(evt_idx)
            _check_missing(_get_col(df, config.amt_col)[evt_idx], config.amt_col)
            _check_missing(_get_col(df, config.rate_col)[evt_idx], config.rate_col)
            _check_missing(_get_col(df, config.cmt_col)[evt_idx], config.cmt_col)
            # Observation rows do not use AMT/RATE, so only event rows must be finite.
            _check_finite(_get_col(df, config.amt_col), config.amt_col, evt_idx)
            _check_finite(_get_col(df, config.rate_col), config.rate_col, evt_idx)
            # A zero-amount infusion has zero duration: the numerical path stops the rate
            # at once while the closed-form path leaves it running forever (#308).
            # Event-only individuals stay legal without a DE (#237.29); with one, every
            # solve path indexes the individual's first observation time.
            if model.de.de !== nothing
                # The event builder converts these columns of event rows with Float64(...).
                for c in filter(!isnothing, (config.amt_col, config.rate_col, config.ss_col, config.ii_col, config.addl_col))
                    col = _get_col(df, c)
                    bad = findfirst(r -> !(col[r] isa Union{Real, Missing}), evt_idx)
                    bad === nothing ||
                        error("Column $(c) must contain numeric values on event rows ($(config.evid_col) != 0); row $(evt_idx[bad]) has $(repr(col[evt_idx[bad]])) of type $(typeof(col[evt_idx[bad]])). If the table was read from a file with '.' placeholders, read them as missing (e.g. CSV.read(...; missingstring = \".\")).")
                end
                amt_all = _get_col(df, config.amt_col)
                rate_all = _get_col(df, config.rate_col)
                tvals_all = _get_col(df, config.time_col)
                ids_all = _get_col(df, config.primary_id)
                for i in evt_idx
                    if evid[i] == 1 && rate_all[i] != 0 && amt_all[i] == 0
                        error("Infusion event for $(config.primary_id) $(ids_all[i]) at time $(tvals_all[i]) has $(config.amt_col)=0 and $(config.rate_col)=$(rate_all[i]). A zero-amount infusion has no defined duration; use $(config.rate_col)=0 for a bolus or a nonzero $(config.amt_col).")
                    end
                end
                dosing_only = [
                    string(id) for (id, rws) in _group_row_indices(ids_all)
                        if !any(r -> isequal(evid[r], 0), rws)
                ]
                isempty(dosing_only) ||
                    error("$(config.primary_id) $(join(sort(dosing_only), ", ")) has only event rows ($(config.evid_col) != 0). With a @DifferentialEquation each individual needs at least one $(config.evid_col) == 0 row.")
                _check_dose_codes(model, df, evt_idx, config)
            end
            # Without a DE block, EVID only excludes rows from the observations -- the
            # dose amounts have nowhere to go (#174).
            if model.de.de === nothing &&
                    (
                    any(!=(0), _get_col(df, config.amt_col)[evt_idx]) ||
                        any(!=(0), _get_col(df, config.rate_col)[evt_idx])
                )
                @warn "Model has no @DifferentialEquation block, so the nonzero $(config.amt_col)/$(config.rate_col) values on $(config.evid_col) event rows are ignored; those rows only drop out of the observations."
            end
        end
    elseif model.de.de !== nothing && hasproperty(df, config.amt_col) &&
            !_is_covariate_column(model, config.amt_col) &&
            any(x -> !ismissing(x) && x != 0, _get_col(df, config.amt_col))
        @warn "Column $(config.amt_col) has nonzero values, but evid_col is not set, so no doses are applied and all rows are observations. Pass evid_col to use the event columns."
    end

    # An all-missing outcome frame is a legitimate *simulation* target (`simulate_data`
    # fills it in) but yields an empty likelihood that still "converges" when fitted, so
    # it warns here and is refused by `fit_model` (#208, #212).
    _has_observations(df, config) ||
        @warn "No observed values found: every row of $(join(string.(config.obs_cols), ", ")) is missing" *
        (
        config.evid_col === nothing ? "" :
            " or excluded by $(config.evid_col) != 0"
    ) *
        ". This DataModel can be simulated from, but cannot be fitted."

    # Check that obs_cols from @formulas exist in the data.
    formula_obs = get_formulas_meta(model.formulas.formulas).obs_names
    if !isempty(formula_obs)
        missing_cols = [s for s in formula_obs if !(s in config.obs_cols)]
        !isempty(missing_cols) &&
            error("Missing observation columns $(missing_cols) required by @formulas. Add them to the data.")
    end
    _validate_covariates_missing(model, df, config)
    _validate_model_fun_cov_inputs(model, df)
    return nothing
end

# `NN(x, ζ)` with a covariate `x`: the static check cannot see the cell shape, so the
# cells are checked against the network's input length here (#707).
function _validate_model_fun_cov_inputs(model, df)
    params = get_params(model.fixed.fixed)
    by_fun = Dict{Symbol, Any}()
    for name in keys(params)
        p = getproperty(params, name)
        hasproperty(p, :function_name) && (by_fun[p.function_name] = p)
    end
    isempty(by_fun) && return nothing
    covs = model.covariates.covariates.params
    ir = get_formulas_ir(model.formulas.formulas)
    exprs = Any[ir.det_exprs..., ir.obs_exprs..., values(get_re_dist_exprs(model.random.random))...]
    model.de.de === nothing || append!(exprs, get_de_lines(model.de.de))
    model.de.prede === nothing || append!(exprs, get_prede_lines(model.de.prede))
    calls = Tuple{Symbol, Any, Union{Nothing, Int}}[]
    foreach(ex -> _nl_collect_fun_calls!(calls, ex, Set(keys(by_fun))), exprs)
    for (fun, arg, _) in calls
        (arg isa Symbol && hasproperty(covs, arg)) || continue
        c = getproperty(covs, arg)
        (c isa Covariate || c isa ConstantCovariate) || continue
        p = by_fun[fun]
        want = _nl_fun_in_dim(p)
        (want === nothing || p isa SplineParameters) && continue
        for v in _get_col(df, c.column)
            ismissing(v) && continue
            v isa Number &&
                error("$(fun) (parameter $(p.name)) expects a length-$(want) input vector; covariate `$(arg)` holds scalars. Write $(fun)([$(want == 1 ? string(arg) : "a, b, ...")], $(p.name)).")
            v isa AbstractVector && length(v) != want &&
                error("$(fun) (parameter $(p.name)) expects a length-$(want) input vector; covariate `$(arg)` holds cells of length $(length(v)).")
        end
    end
    return nothing
end

function _check_covariate_missing(
        df, col::Symbol, idx, cov_name::Symbol, scope::AbstractString
    )
    data = idx === nothing ? _get_col(df, col) : _get_col(df, col)[idx]
    k = findfirst(ismissing, data)
    if k !== nothing
        row = idx === nothing ? k : idx[k]
        error("Covariate $(cov_name) uses column $(col), but $(col) contains missing values ($(count(ismissing, data)) of $(length(data)) checked on $(scope), first at row $(row)). Remove/replace missings before constructing DataModel.")
    end
    return nothing
end

# A constant covariate is read from the individual's non-missing rows, so it may be
# missing on some rows (e.g. dose records) but needs one value per individual (#536).
function _check_constant_covariate_present(df, col::Symbol, id_groups, cov_name::Symbol, primary_id::Symbol)
    data = _get_col(df, col)
    for (id, rows) in id_groups
        all(r -> ismissing(data[r]), rows) &&
            error("Covariate $(cov_name) uses column $(col), but $(col) is missing on every row of $(primary_id) $(id). A constant covariate needs at least one non-missing value per individual. Leave out these individuals or impute the value (see the section on missing values in the covariates documentation).")
    end
    return nothing
end

# Missings are validated by declaration, not by formula usage: a covariate used only in
# a RE distribution or the DE otherwise failed much later inside a distribution (#309.5).
function _validate_covariates_missing(model, df, config::DataModelConfig)
    covariates = model.covariates.covariates
    isempty(covariates.names) && return nothing
    params = covariates.params
    obs_idx = if config.evid_col === nothing
        nothing
    else
        evid = _get_col(df, config.evid_col)
        findall(==(0), evid)
    end
    obs_scope = config.evid_col === nothing ? "all rows" : "observation rows"
    id_groups = sort!(collect(_group_row_indices(_get_col(df, config.primary_id))); by = first ∘ last)
    for name in covariates.names
        p = getfield(params, name)
        if p isa Covariate
            _check_covariate_missing(df, p.column, obs_idx, name, obs_scope)
        elseif p isa CovariateVector
            for c in p.columns
                _check_covariate_missing(df, c, obs_idx, name, obs_scope)
            end
        elseif p isa ConstantCovariate
            _check_constant_covariate_present(df, p.column, id_groups, name, config.primary_id)
        elseif p isa ConstantCovariateVector
            for c in p.columns
                _check_constant_covariate_present(df, c, id_groups, name, config.primary_id)
            end
        elseif p isa DynamicCovariate
            _check_covariate_missing(df, p.column, nothing, name, "all rows")
        elseif p isa DynamicCovariateVector
            for c in p.columns
                _check_covariate_missing(df, c, nothing, name, "all rows")
            end
        end
    end
    return nothing
end

@inline _is_observed_markov_outcome_dist(::Any) = false
@inline _is_observed_markov_outcome_dist(::DiscreteTimeObservedStatesMarkovModel) = true
@inline _is_observed_markov_outcome_dist(::ContinuousTimeObservedStatesMarkovModel) = true
@inline _is_observed_markov_outcome_dist(::CoarsedObservedStatesMarkovModel) = true

@inline _is_observed_markov_call_name(name) = (
    name ===
        :DiscreteTimeObservedStatesMarkovModel
) ||
    (
    name ===
        :ContinuousTimeObservedStatesMarkovModel
) ||
    (name === :coarsed)

function _has_observed_markov_outcomes(model)
    ir = get_formulas_ir(model.formulas.formulas)
    return any(_is_observed_markov_call_name, ir.call_heads)
end

@inline _is_coarsed_observed_markov_outcome_dist(::Any) = false
@inline _is_coarsed_observed_markov_outcome_dist(::CoarsedObservedStatesMarkovModel) = true

function _count_observation_vectors(df, config::DataModelConfig, col::Symbol)
    vals = if config.evid_col === nothing
        _get_col(df, col)
    else
        evid = _get_col(df, config.evid_col)
        obs_idx = findall(==(0), evid)
        _get_col(df, col)[obs_idx]
    end
    n_nonmissing = 0
    n_vectors = 0
    n_nonvectors = 0
    for v in vals
        ismissing(v) && continue
        n_nonmissing += 1
        if v isa AbstractVector
            n_vectors += 1
        else
            n_nonvectors += 1
        end
    end
    return n_nonmissing, n_vectors, n_nonvectors
end

@light function _validate_observed_markov_coarsed_usage(model, df, config::DataModelConfig)
    isempty(config.obs_cols) && return nothing
    _has_observed_markov_outcomes(model) || return nothing
    # the probe has no ODE solution; the likelihood reports a wrong encoding
    model.de.de === nothing || return nothing
    obs_probe = _probe_first_observation_distributions(
        model,
        df;
        primary_id = config.primary_id,
        time_col = config.time_col,
        evid_col = config.evid_col
    )
    for col in config.obs_cols
        hasproperty(obs_probe, col) || continue
        dist = getproperty(obs_probe, col)
        _is_observed_markov_outcome_dist(dist) || continue

        n_nonmissing, n_vectors, n_nonvectors = _count_observation_vectors(df, config, col)
        n_nonmissing == 0 && continue

        if _is_coarsed_observed_markov_outcome_dist(dist)
            if n_nonvectors > 0
                error(
                    "Observation column $(col) uses `coarsed(...)`, but contains $(n_nonvectors) non-missing " *
                        "entries that are not AbstractVectors (out of $(n_nonmissing) non-missing entries). " *
                        "When using `coarsed(...)`, all non-missing observations must be AbstractVectors."
                )
            end
        else
            if n_vectors > 0
                error(
                    "Observation column $(col) contains $(n_vectors) non-missing AbstractVector entries " *
                        "(out of $(n_nonmissing) non-missing entries), but the model uses a non-coarsed " *
                        "observed Markov model. Wrap the distribution with `coarsed(...)` in @formulas."
                )
            end
        end
    end
    return nothing
end

function _validate_time_col_covariate(model, config::DataModelConfig)
    time_col = config.time_col
    cov = model.covariates.covariates
    params = cov.params
    found = false
    bad = Symbol[]
    for name in cov.names
        p = getfield(params, name)
        if p isa Covariate || p isa DynamicCovariate
            if p.column == time_col || name == time_col
                found = true
            end
        elseif p isa CovariateVector || p isa DynamicCovariateVector
            if time_col in p.columns || name == time_col
                push!(bad, name)
            end
        elseif p isa ConstantCovariate
            if p.column == time_col || name == time_col
                push!(bad, name)
            end
        elseif p isa ConstantCovariateVector
            if time_col in p.columns || name == time_col
                push!(bad, name)
            end
        end
    end
    if !isempty(bad)
        error("time_col $(time_col) must be declared as Covariate() or DynamicCovariate(); it is declared as $(bad).")
    end
    return found ||
        error("time_col $(time_col) must be declared as Covariate() or DynamicCovariate() in @covariates.")
end

# `flat_names` synthesizes `x_1, x_2, ...` for the vector covariate types, which are never
# data columns, so column-level validation has to walk the declared columns (#309).
_covariate_data_columns(p::Union{ConstantCovariate, Covariate, DynamicCovariate}) = (p.column,)
_covariate_data_columns(p::Union{ConstantCovariateVector, CovariateVector, DynamicCovariateVector}) = p.columns

_is_covariate_column(model, c::Symbol) = any(
    n -> c in _covariate_data_columns(getfield(model.covariates.covariates.params, n)),
    model.covariates.covariates.names
)

function _const_cov_columns(covariates, name::Symbol)
    p = getfield(covariates.params, name)
    if p isa ConstantCovariate
        return [p.column]
    elseif p isa ConstantCovariateVector
        return p.columns
    end
    return Symbol[]
end

# `skip_missing = true` compares only the non-missing cells of each column (constant
# covariates, which are read from the non-missing rows; #536).
# Covariate values: numbers compare with ==, so 0.0 and -0.0 are the same value (#543).
_same_cov_value(a, b) = (a isa Number && b isa Number) ? a == b : isequal(a, b)

# Returns group value => ["col: a (row i) vs b (row j)", ...], first differing pair per column.
# Covariate callers pass skip_missing = true and get number ==; group labels keep isequal.
function _check_constant_within_group(
        df, group_col::Symbol, cov_cols::Vector{Symbol}; skip_missing::Bool = false
    )
    bad = Dict{Any, Vector{String}}()
    same = skip_missing ? _same_cov_value : isequal
    gcol = _get_col(df, group_col)
    for c in cov_cols
        col = _get_col(df, c)
        refs = Dict{Any, Int}()
        # Plain row numbers: eachindex of a chunked column (CSV's ChainedVector) yields
        # column-specific index objects that must not be used on the covariate columns.
        for i in _row_indices(gcol)
            skip_missing && ismissing(col[i]) && continue
            g = gcol[i]
            ref = get(refs, g, 0)
            if ref == 0
                refs[g] = i
            elseif !(col[i] === col[ref] || same(col[i], col[ref]))
                msgs = get!(bad, g, String[])
                any(startswith(m, "$(c):") for m in msgs) ||
                    push!(msgs, "$(c): $(repr(col[ref])) (row $(ref)) vs $(repr(col[i])) (row $(i))")
            end
        end
    end
    return bad
end

function _constant_on_of(p)
    (p isa ConstantCovariate || p isa ConstantCovariateVector) && return p.constant_on
    return Symbol[]
end

function _validate_re_group_constants(model, df, covariates)
    re_names = get_re_names(model.random.random)
    isempty(re_names) && return nothing
    re_groups = get_re_groups(model.random.random)
    re_syms = get_re_syms(model.random.random)
    const_names = covariates.constants

    for re in re_names
        deps = [s for s in getfield(re_syms, re) if s in const_names]
        isempty(deps) && continue
        group_col = getfield(re_groups, re)
        cov_cols = Symbol[]
        for dep in deps
            p = getfield(covariates.params, dep)
            constant_on = _constant_on_of(p)
            if !(group_col in constant_on)
                error("RandomEffect $(re) uses constant covariate $(dep), but $(dep) is not declared constant_on for group $(group_col).")
            end
            append!(cov_cols, _const_cov_columns(covariates, dep))
        end
        isempty(cov_cols) && continue
        bad = _check_constant_within_group(df, group_col, cov_cols; skip_missing = true)
        if !isempty(bad)
            details = join(["$(k) => [$(join(bad[k], "; "))]" for k in keys(bad)], ", ")
            cols_str = join(cov_cols, ", ")
            deps_str = join(deps, ", ")
            error("RandomEffect $(re) uses constant covariates [$(deps_str)] (columns: $(cols_str)) in its distribution, but these vary within grouping column $(group_col). Offending group values: $(details). Ensure those covariates are constant within each $(group_col) group, or remove them from the RE distribution.")
        end
    end
    return nothing
end

function _validate_constant_covariates_primary(model, df, primary_id::Symbol, covariates)
    const_names = covariates.constants
    isempty(const_names) && return nothing
    for name in const_names
        p = getfield(covariates.params, name)
        cov_cols = _const_cov_columns(covariates, name)
        isempty(cov_cols) && continue

        # Must be constant within primary_id
        bad_primary = _check_constant_within_group(df, primary_id, cov_cols; skip_missing = true)
        if !isempty(bad_primary)
            details = join(["$(k) => [$(join(bad_primary[k], "; "))]" for k in keys(bad_primary)], ", ")
            error("Constant covariate $(name) (columns: $(cov_cols)) varies within primary_id $(primary_id). Offending ids: $(details). Constant covariates must be constant within primary_id.")
        end

        # Must be constant within each constant_on group, if specified
        constant_on = _constant_on_of(p)
        for grp in constant_on
            bad = _check_constant_within_group(df, grp, cov_cols; skip_missing = true)
            if !isempty(bad)
                details = join(["$(k) => [$(join(bad[k], "; "))]" for k in keys(bad)], ", ")
                error("Constant covariate $(name) (columns: $(cov_cols)) varies within constant_on group $(grp). Offending group values: $(details). Constant covariates must be constant within all constant_on groups and primary_id.")
            end
        end
    end
    return nothing
end

function _validate_prede_random_effects(model, df, primary_id::Symbol)
    prede = model.de.prede
    prede === nothing && return nothing
    re_names = get_re_names(model.random.random)
    isempty(re_names) && return nothing
    used = Set(get_prede_syms(prede))
    re_groups = get_re_groups(model.random.random)
    for re in re_names
        re in used || continue
        group_col = getfield(re_groups, re)
        group_col == primary_id && continue
        # preDE is evaluated once per individual, so a random effect at a coarser level
        # (e.g. site) is fine as long as its level does not change within an individual.
        bad = _check_constant_within_group(df, primary_id, [group_col])
        if !isempty(bad)
            details = join(["$(k) => [$(join(bad[k], "; "))]" for k in keys(bad)], ", ")
            error("@preDifferentialEquation uses random effect $(re) grouped by $(group_col), which varies within primary_id $(primary_id). Offending ids: $(details). Random effects used in preDE must be constant within each individual.")
        end
    end
    return nothing
end

# Per-RE covariate symbols used in each random effect's distribution (sorted).
# Operates on (re, covariates) directly so validators can run before a DataModel exists.
function _re_used_covariates(re, covariates)
    cov_syms = Set(
        vcat(
            covariates.names, covariates.constants,
            covariates.varying, covariates.dynamic
        )
    )
    re_syms = get_re_syms(re)
    pairs = Pair{Symbol, Vector{Symbol}}[]
    for r in get_re_names(re)
        syms = getfield(re_syms, r)
        used = sort([s for s in syms if s in cov_syms])
        push!(pairs, r => used)
    end
    return NamedTuple(pairs)
end

function _validate_re_dist_covariates(model, covariates)
    re = model.random.random
    used_map = _re_used_covariates(re, covariates)
    const_syms = Set(covariates.constants)
    for r in get_re_names(re)
        used = getfield(used_map, r)
        bad = [s for s in used if !(s in const_syms)]
        if !isempty(bad)
            error("Random effect $(r) uses non-constant covariates $(bad) in its distribution. Only ConstantCovariate is allowed in random-effect distributions.")
        end
    end
    return
end

@inline _is_continuous_time_hmm_dist(dist) = (dist isa ContinuousTimeDiscreteStatesHMM) ||
    (dist isa MVContinuousTimeDiscreteStatesHMM)

@inline _is_continuous_time_hmm_call_name(name) = (
    name ===
        :ContinuousTimeDiscreteStatesHMM
) ||
    (
    name ===
        :MVContinuousTimeDiscreteStatesHMM
)

function _probe_random_effects(model, const_cov::NamedTuple)
    re_names = get_re_names(model.random.random)
    isempty(re_names) && return ComponentArray()
    θ0 = get_θ0_untransformed(model.fixed.fixed)
    dists_builder = create_random_effect_distribution(model.random.random)
    dists = dists_builder(θ0, const_cov, get_model_funs(model), get_helper_funs(model))
    rng = Random.MersenneTwister(0)
    pairs = Pair{Symbol, Any}[]
    for re in re_names
        dist = getproperty(dists, re)
        push!(pairs, re => rand(rng, dist))
    end
    return ComponentArray(NamedTuple(pairs))
end

# The state of a recursion replaces covariates by name. With any other name the formulas would
# silently use the placeholder column.
function _validate_recursion(model, const_cov::NamedTuple)
    helpers = get_helper_funs(model)
    _has_recursion(helpers) || return nothing
    haskey(helpers, :recursion_start) || error("A recursion over the rows needs the helper `recursion_start` beside `recursion_update`.")
    pre = calculate_prede(model, get_θ0_untransformed(model.fixed.fixed), _probe_random_effects(model, const_cov), const_cov)
    cov = get_covariates(model)
    allowed = setdiff(cov.varying, cov.dynamic, [:t])
    bad = setdiff(keys(helpers.recursion_start(pre, const_cov)), allowed)
    isempty(bad) ||
        error("`recursion_start` returns the state(s) $(join(bad, ", ")), which @covariates does not declare as `Covariate()`. @formulas reads a state under the name of such a covariate: declare `$(first(bad)) = Covariate()` and add a column to the data, or use the name of a declared one ($(isempty(allowed) ? "none" : join(allowed, ", "))).")
    return nothing
end

function _probe_varying_covariates(covariates, df, rows, obs_row::Int, time_col::Symbol)
    vary = _build_vary_cov(covariates, df, rows, [obs_row], time_col, true)
    dyn = _build_dyn_cov(covariates, df, rows, time_col)
    t_obs = _get_col(df, time_col)[[obs_row]]
    return _vary_row(vary, dyn, t_obs, 1)
end

function _probe_first_observation_distributions(
        model,
        df;
        primary_id::Symbol,
        time_col::Symbol,
        evid_col::Union{Nothing, Symbol} = nothing
    )
    cov = model.covariates.covariates
    _, groups = _group_indices(df, primary_id)
    for rows in groups
        obs_rows = if evid_col === nothing
            rows
        else
            evid = _get_col(df, evid_col)[rows]
            rows[findall(==(0), evid)]
        end
        isempty(obs_rows) && continue
        const_cov = _build_const_cov(cov, df, rows)
        η = _probe_random_effects(model, const_cov)
        vary = _probe_varying_covariates(cov, df, rows, obs_rows[1], time_col)
        θ0 = get_θ0_untransformed(model.fixed.fixed)
        return calculate_formulas_obs(model, θ0, η, const_cov, _rec_probe(model, θ0, η, const_cov, vary))
    end
    return NamedTuple()
end

function _has_continuous_time_hmm_outcomes(
        model,
        df;
        primary_id::Symbol,
        time_col::Symbol,
        evid_col::Union{Nothing, Symbol} = nothing
    )
    ir = get_formulas_ir(model.formulas.formulas)
    any(_is_continuous_time_hmm_call_name, ir.call_heads) && return true
    model.de.de !== nothing && return false
    try
        obs = _probe_first_observation_distributions(
            model,
            df;
            primary_id = primary_id,
            time_col = time_col,
            evid_col = evid_col
        )
        for name in get_formulas_meta(model.formulas.formulas).obs_names
            hasproperty(obs, name) || continue
            _is_continuous_time_hmm_dist(getproperty(obs, name)) && return true
        end
    catch
        return false
    end
    return false
end

function _supports_row_varying_re_groups(
        model,
        df;
        primary_id::Symbol,
        time_col::Symbol,
        evid_col::Union{Nothing, Symbol} = nothing
    )
    return model.de.de === nothing
end

"""
    get_re_covariate_usage(dm::DataModel) -> NamedTuple
    get_re_covariate_usage(res::FitResult; dm = nothing) -> NamedTuple

Covariates used in the distribution of each random effect, as a `NamedTuple` mapping each
random-effect name to a sorted `Vector{Symbol}` of covariate names (empty if the
distribution uses none). For a fit result, the stored `DataModel` is used unless `dm` is
given; a result without a stored `DataModel` needs `dm`.
"""
function get_re_covariate_usage(dm::DataModel)
    return _re_used_covariates(dm.model.random.random, dm.model.covariates.covariates)
end

function _validate_re_group_within_primary(model, df, config::DataModelConfig)
    re_names = get_re_names(model.random.random)
    isempty(re_names) && return nothing
    primary_id = config.primary_id
    _supports_row_varying_re_groups(
        model,
        df;
        primary_id = primary_id,
        time_col = config.time_col,
        evid_col = config.evid_col
    ) && return nothing
    re_groups = get_re_groups(model.random.random)
    for re in re_names
        group_col = getfield(re_groups, re)
        group_col == primary_id && continue
        bad = _check_constant_within_group(df, primary_id, [group_col])
        if !isempty(bad)
            details = join(["$(k) => [$(join(bad[k], "; "))]" for k in keys(bad)], ", ")
            error("RandomEffect $(re) is grouped by $(group_col), which varies within primary_id $(primary_id). Offending ids: $(details). In an ODE model a random effect has one value per $(primary_id). For occasion effects use a vector with one entry per occasion (`MvNormal`, `column = :$(primary_id)`) and pick the entry in @DifferentialEquation with a `DynamicCovariate` that holds the occasion number. Do not give every occasion its own $(primary_id) unless the states are back at their start: what is left from the occasion before would be lost and bias the estimates.")
        end
    end
    return nothing
end

function _validate_re_group_missing(model, df)
    re_names = get_re_names(model.random.random)
    isempty(re_names) && return nothing
    re_groups = get_re_groups(model.random.random)
    seen = Set{Symbol}()
    for re in re_names
        group_col = getfield(re_groups, re)
        group_col in seen && continue
        push!(seen, group_col)
        col = _get_col(df, group_col)
        if any(ismissing, col)
            error("Random-effect grouping column $(group_col) contains missing values. Random-effect levels must be explicit and non-missing. Either drop rows with missing $(group_col), or replace missings with an explicit custom level before constructing DataModel.")
        end
    end
    return nothing
end

function _validate_re_group_identifiability(model, df, config::DataModelConfig)
    re_names = get_re_names(model.random.random)
    isempty(re_names) && return
    re_groups = get_re_groups(model.random.random)
    obs_rows = if config.evid_col === nothing
        _row_indices(_get_col(df, config.primary_id))
    else
        evid = _get_col(df, config.evid_col)
        findall(==(0), evid)
    end
    for re in re_names
        group_col = getfield(re_groups, re)
        vals = _get_col(df, group_col)[obs_rows]
        length(unique(vals)) == length(vals) || continue
        @warn "RandomEffect $(re) grouped by $(group_col) has unique values for every observation. This can be weakly identified (e.g., confounding with residual noise) and may lead to unstable estimation. Use repeated observations per level when possible, and validate with identifiability_report(...)."
    end
    return nothing
end

const _warned_numeric_re_group_cols = Set{Vector{Symbol}}()
const _warned_numeric_re_group_cols_lock = ReentrantLock()

function _info_numeric_re_group_levels(model, df)
    re_names = get_re_names(model.random.random)
    isempty(re_names) && return nothing
    re_groups = get_re_groups(model.random.random)
    group_cols = Symbol[]
    for re in re_names
        col = getfield(re_groups, re)
        col in group_cols || push!(group_cols, col)
    end
    numeric_cols = Symbol[]
    for col in group_cols
        vals = _get_col(df, col)
        any(v -> v isa Number, vals) || continue
        push!(numeric_cols, col)
    end
    isempty(numeric_cols) && return nothing
    sort!(numeric_cols)
    first_time = @lock _warned_numeric_re_group_cols_lock begin
        numeric_cols in _warned_numeric_re_group_cols ? false :
            (push!(_warned_numeric_re_group_cols, numeric_cols); true)
    end
    first_time || return nothing
    cols_str = join(string.(numeric_cols), ", ")
    @info "DataModel detected numeric random-effect grouping levels in column(s) $(cols_str). Numbers cannot be NamedTuple keys, so pass `constants_re` for these levels as a Dict, e.g. `constants_re = (; η = Dict(1 => 0.0))`."
    return nothing
end

function _group_indices(df, primary_id::Symbol)
    n = length(_get_col(df, primary_id))
    groups = Dict{Any, Vector{Int}}()
    for i in 1:n
        key = _get_col(df, primary_id)[i]
        push!(get!(groups, key, Int[]), i)
    end
    keys_sorted = collect(keys(groups))
    try
        keys_sorted = sort(keys_sorted)
    catch err
        if !(err isa MethodError)
            rethrow(err)
        end
    end
    return keys_sorted, [groups[k] for k in keys_sorted]
end

# Materialise a covariate-vector value from a NamedTuple of its per-column entries.
# When every entry is `Real`, return a `ComponentArray` so the value behaves both as a
# labeled record (`x.Age`, `x.weight`) AND as a numeric vector (`x' * β`, `dot(x, β)`,
# `sum(x)`, indexing). Non-numeric (e.g. categorical) covariate vectors stay NamedTuples:
# field access still works and vector arithmetic is undefined for them anyway. The branch
# is decided at compile time from the NamedTuple type, so the hot per-row path stays
# type-stable.
@generated function _covariate_vector(nt::NamedTuple{names, types}) where {names, types}
    fts = fieldtypes(types)
    if !isempty(fts) && all(ft -> ft <: Real, fts)
        # Axis fixed at compile time: `ComponentArray(nt)` rebuilds it per call (#712).
        T = promote_type(fts...)
        ax = Axis{NamedTuple{names}(ntuple(identity, length(names)))}()
        return :(ComponentArray(collect($T, Tuple(nt)), $ax))
    else
        return :(nt)
    end
end

# Row `idx` of a covariate vector stored as columns. Same-eltype columns fill the vector
# directly, skipping the per-row NamedTuple that is slow for wide vectors (#712).
_covariate_vector_at(cols::NamedTuple, idx::Int) = _covariate_vector(map(x -> x[idx], cols))
# Not inlined: inlined, the runtime `getfield` boxes `cols` once per column.
@generated function _covariate_vector_at(
        cols::NamedTuple{names, <:Tuple{AbstractVector{T}, Vararg{AbstractVector{T}}}}, idx::Int
    ) where {names, T <: Real}
    N = length(names)
    ax = Axis{NamedTuple{names}(ntuple(identity, N))}()
    return quote
        $(Expr(:meta, :noinline))
        out = Vector{$T}(undef, $N)
        for i in 1:$N
            out[i] = getfield(cols, i)[idx]
        end
        ComponentArray(out, $ax)
    end
end

# First non-missing cell of `col` over `rows` (the first cell when all are missing).
function _first_nonmissing(col, rows)
    for r in rows
        v = col[r]
        ismissing(v) || return v
    end
    return col[first(rows)]
end

# A constant covariate is taken from the non-missing rows of `rows` (#536).
function _build_const_cov(covariates, df, rows)
    params = covariates.params
    out = Pair{Symbol, Any}[]
    for name in covariates.constants
        p = getfield(params, name)
        if p isa ConstantCovariate
            val = _first_nonmissing(_get_col(df, p.column), rows)
            push!(out, name => val)
        elseif p isa ConstantCovariateVector
            vals = _covariate_vector(
                NamedTuple{Tuple(p.columns)}(
                    Tuple(
                        _first_nonmissing(_get_col(df, c), rows)
                            for c in p.columns
                    )
                )
            )
            push!(out, name => vals)
        end
    end
    return NamedTuple(out)
end

function _build_vary_cov(covariates, df, rows, obs_rows, time_col, include_t::Bool)
    params = covariates.params
    out = Pair{Symbol, Any}[]
    if include_t
        push!(out, :t => _get_col(df, time_col)[obs_rows])
    end
    for name in covariates.varying
        p = getfield(params, name)
        if p isa Covariate
            col = p.column
            push!(out, name => _narrow_if_observed(_get_col(df, col)[obs_rows]))
        elseif p isa CovariateVector
            vals = NamedTuple{Tuple(p.columns)}(
                Tuple(
                    _narrow_if_observed(_get_col(df, c)[obs_rows])
                        for c in p.columns
                )
            )
            push!(out, name => vals)
        elseif p isa DynamicCovariate || p isa DynamicCovariateVector
            # dynamic covariates are handled separately
        end
    end
    return NamedTuple(out)
end

function _build_saveat(
        df, rows, obs_rows, time_col, config::DataModelConfig,
        time_offsets::Vector{Float64},
        callback_times::Vector{Float64} = Float64[];
        tspan = (-Inf, Inf)
    )
    config.saveat_mode == :dense && return nothing
    tvals = _get_col(df, time_col)[obs_rows]
    if !isempty(time_offsets)
        expanded = Float64[]
        for t in tvals
            for off in time_offsets
                # the formulas clamp an out-of-span time (a row where its outcome is
                # missing) into the span; the clamped time must be a saved point
                push!(expanded, clamp(t + off, tspan...))
            end
        end
        tvals = expanded
    end
    if config.evid_col !== nothing
        evid = _get_col(df, config.evid_col)[rows]
        evt_idx = findall(!=(0), evid)
        if !isempty(evt_idx)
            tvals = vcat(tvals, _get_col(df, time_col)[rows][evt_idx])
        end
    end
    # Include infusion stop times (and any other callback-fire times) so that
    # the saved ODE solution captures the state at those critical events.
    if !isempty(callback_times)
        tvals = vcat(tvals, callback_times)
    end
    return sort(unique(tvals))
end

# Sequential outcomes use their distribution on rows without an observation too (the
# forward filter propagates through them), so all their rows count as observed below.
const _SEQUENTIAL_OUTCOME_HEADS = Set{Symbol}(
    [
        :DiscreteTimeDiscreteStatesHMM, :MVDiscreteTimeDiscreteStatesHMM,
        :ContinuousTimeDiscreteStatesHMM, :MVContinuousTimeDiscreteStatesHMM,
        :DiscreteTimeObservedStatesMarkovModel, :ContinuousTimeObservedStatesMarkovModel,
        :ObservedStatesMarkovModel, :CoarsedObservedStatesMarkovModel,
    ]
)

function _collect_known_time_args!(out, ex, name_set, vc_syms, known, excl)
    ex isa Expr || return out
    if ex.head == :call && ex.args[1] isa Symbol && ex.args[1] in name_set && length(ex.args) == 2
        arg = ex.args[2]
        # the same selection as `_formulas_replace_state_calls`
        if arg !== :t && (_formulas_arg_uses_time(arg) || (arg isa Symbol && arg in vc_syms)) &&
                _formula_time_known(arg, known, excl)
            push!(out, arg)
        end
    end
    for a in ex.args
        _collect_known_time_args!(out, a, name_set, vc_syms, known, excl)
    end
    return out
end

"""
    _formula_time_queries(model, state_names, signal_names, cov)

The state/signal time arguments that a `DataModel` can evaluate per row (literal and
covariate offsets, see `_formula_time_known`), per outcome: the arguments in the outcome's
expression and in the deterministic nodes it depends on. Returns tuples
`(outcome, literal offsets, other arguments, all_rows)`; `all_rows` marks sequential
outcomes, whose rows without an observation also enter the likelihood.
"""
function _formula_time_queries(model, state_names, signal_names, cov)
    out = Tuple{Symbol, Vector{Float64}, Vector{Any}, Bool}[]
    name_set = Set{Symbol}(vcat(state_names, signal_names))
    isempty(name_set) && return out
    known = _formula_time_known_syms(cov.constants, cov.varying, cov.dynamic, keys(get_helper_funs(model)))
    vc_syms = Set{Symbol}(cov.varying)
    excl = Set{Symbol}(vcat(collect(keys(get_helper_funs(model))), collect(keys(get_model_funs(model)))))
    for (y, exs, all_rows) in _outcome_exprs(get_formulas_ir(model.formulas.formulas))
        args = Any[]
        foreach(ex -> _collect_known_time_args!(args, ex, name_set, vc_syms, known, excl), exs)
        isempty(args) && continue
        unique!(args)
        lit = Float64[]
        other = Any[]
        for a in args
            off = _extract_time_offset(a)
            off === nothing ? push!(other, a) : push!(lit, off)
        end
        push!(out, (y, unique!(lit), other, all_rows))
    end
    return out
end

"""
    _outcome_exprs(ir)

Per outcome of the formulas: `(outcome, expressions, all_rows)`, the expressions being the
outcome's own and those of the deterministic nodes it uses. `all_rows` marks sequential
outcomes, whose rows without an observation also enter the likelihood.
"""
function _outcome_exprs(ir)
    dets = _formulas_outcome_dets(ir)
    return map(eachindex(ir.obs_names)) do j
        exs = Any[ir.obs_exprs[j]; ir.det_exprs[dets[j]]]
        heads = Set{Symbol}()
        foreach(ex -> _formulas_collect_call_symbols(ex, heads), exs)
        (ir.obs_names[j], exs, !isdisjoint(heads, _SEQUENTIAL_OUTCOME_HEADS))
    end
end

# Literal offsets of the shifted dynamic-covariate calls outside guarded branches, per
# outcome: `(outcome, covariate names, offsets, all_rows)` (see `_formulas_clamp_dyn_calls`).
function _dyn_cov_offset_queries(ir, dynamic::Vector{Symbol})
    out = Tuple{Symbol, Vector{Symbol}, Vector{Float64}, Bool}[]
    for (y, exs, all_rows) in _outcome_exprs(ir)
        names = Symbol[]
        offs = Float64[]
        for name in dynamic
            o = Float64[]
            foreach(ex -> _collect_time_offsets(ex, Set([name]), o, Ref(false); skip_guarded = true), exs)
            filter!(!iszero, o)
            isempty(o) || (push!(names, name); append!(offs, o))
        end
        isempty(offs) || push!(out, (y, names, unique!(offs), all_rows))
    end
    return out
end

# Per observation row, whether each outcome is scored there: observed, or sequential (#567).
function _scored_rows(obs::NamedTuple, outcomes)
    n = isempty(obs) ? 0 : length(first(obs))
    names = Tuple(first.(outcomes))
    return [
        NamedTuple{names}(map(o -> o[2] || !_obs_is_missing(getfield(obs, o[1])[k]), Tuple(outcomes)))
            for k in 1:n
    ]
end

function _param_time_calls!(out, ex, name_set, vc_syms, known, excl)
    ex isa Expr || return out
    if ex.head == :call && ex.args[1] isa Symbol && ex.args[1] in name_set && length(ex.args) == 2
        arg = ex.args[2]
        # the same selection as `_formulas_replace_state_calls`, minus the known times
        arg !== :t && (_formulas_arg_uses_time(arg) || (arg isa Symbol && arg in vc_syms)) &&
            !_formula_time_known(arg, known, excl) && push!(out, ex)
    end
    foreach(a -> _param_time_calls!(out, a, name_set, vc_syms, known, excl), ex.args)
    return out
end

"""
    _param_time_calls(model) -> Vector{Expr}

The `@formulas` calls of a DE state or signal at a time that depends on parameters
(`x(t + τ)`), which `DataModel` cannot check or include in the integration span.
"""
function _param_time_calls(model)
    out = Expr[]
    de = get_de(model)
    de === nothing && return out
    name_set = Set{Symbol}(vcat(get_de_states(de), get_de_signals(de)))
    cov = get_covariates(model)
    known = _formula_time_known_syms(cov.constants, cov.varying, cov.dynamic, keys(get_helper_funs(model)))
    excl = Set{Symbol}(vcat(collect(keys(get_helper_funs(model))), collect(keys(get_model_funs(model)))))
    ir = get_formulas_ir(model.formulas.formulas)
    vc_syms = Set{Symbol}(cov.varying)
    foreach(ex -> _param_time_calls!(out, ex, name_set, vc_syms, known, excl), vcat(ir.det_exprs, ir.obs_exprs))
    return unique!(out)
end
_has_param_time_queries(model) = !isempty(_param_time_calls(model))

# Value of a time argument accepted by `_formula_time_known` on one row.
function _formula_time_value(ex, vrow::NamedTuple, const_cov::NamedTuple)
    ex isa Number && return ex
    if ex isa Symbol
        ex === :t && return vrow.t
        return hasproperty(vrow, ex) ? getproperty(vrow, ex) : getproperty(const_cov, ex)
    end
    ex.head === :. && return getproperty(_formula_time_value(ex.args[1], vrow, const_cov), ex.args[2].value)
    f = getfield(Base, ex.args[1])
    return f((_formula_time_value(a, vrow, const_cov) for a in @view ex.args[2:end])...)
end

# Smallest and largest formula time per individual over the rows on which each outcome is
# observed, for the queries of `_formula_time_queries`; `lo_y` names the outcome with the
# smallest time. Rows where an outcome is missing are skipped: there the formulas clamp the
# time into the integration span.
function _formula_query_range(queries, df, obs_rows, vary, dyn, tobs, const_cov)
    lo, hi, lo_y = Inf, -Inf, Symbol()
    for (y, lit, other, all_rows) in queries
        ycol = _get_col(df, y)
        for k in eachindex(obs_rows)
            (all_rows || !ismissing(ycol[obs_rows[k]])) || continue
            for off in lit
                τ = tobs[k] + off
                τ < lo && ((lo, lo_y) = (τ, y))
                hi = max(hi, τ)
            end
            isempty(other) && continue
            vrow = _vary_row(vary, dyn, tobs, k)
            for a in other
                τ = _formula_time_value(a, vrow, const_cov)
                τ isa Union{Real, AbstractVector{<:Real}} || continue
                for s in τ
                    s < lo && ((lo, lo_y) = (Float64(s), y))
                    hi = max(hi, Float64(s))
                end
            end
        end
    end
    return lo, hi, lo_y
end

# Interpolation nodes with repeated times collapsed to the first row; also returns the
# first time with two different values as (t, a, b), or nothing (#543).
function _dyn_nodes(y, t)
    isempty(t) && return y, t, nothing
    keep = [1]
    conflict = nothing
    for i in 2:length(t)
        j = keep[end]
        if t[i] == t[j]
            if conflict === nothing && !_same_cov_value(y[i], y[j])
                conflict = (t[i], y[j], y[i])
            end
        else
            push!(keep, i)
        end
    end
    return y[keep], t[keep], conflict
end

# Spline/polynomial interpolants need distinct nodes; constant and linear ones keep all rows.
# SmoothedConstantInterpolation smooths over at most half the distance to the next row, so a
# repeated row would switch it off there: rows that repeat time and value are left out.
function _dyn_interpolant(itp, y, t)
    if itp === SmoothedConstantInterpolation
        keep = [i for i in 1:length(t) if i == 1 || t[i] != t[i - 1] || !_same_cov_value(y[i], y[i - 1])]
        return length(keep) > 1 ? itp(y[keep], t[keep]) : itp(y, t)
    end
    itp in _DUP_TIME_UNSAFE_INTERPOLATIONS || return itp(y, t)
    yu, tu, _ = _dyn_nodes(y, t)
    return itp(yu, tu)
end

# Times where a stepwise dynamic covariate of the DE changes its value.
function _dyn_knots(covariates, df, rows, t, de_dyn)
    out = Float64[]
    for name in de_dyn
        p = getfield(covariates.params, name)
        p isa DynamicCovariate && p.interpolation === DataInterpolations.ConstantInterpolation || continue
        y = _get_col(df, p.column)[rows]
        append!(out, t[i] for i in 2:length(t) if !isequal(y[i], y[i - 1]))
    end
    return sort!(unique!(out))
end

function _build_dyn_cov(covariates, df, rows, time_col)
    params = covariates.params
    t = _get_col(df, time_col)[rows]
    out = Pair{Symbol, Any}[]
    for name in covariates.dynamic
        p = getfield(params, name)
        if p isa DynamicCovariate
            col = p.column
            y = _get_col(df, col)[rows]
            interp = _dyn_interpolant(p.interpolation, y, t)
            push!(out, name => interp)
        elseif p isa DynamicCovariateVector
            vals = NamedTuple{Tuple(p.columns)}(
                Tuple(
                    _dyn_interpolant(p.interpolations[i], _get_col(df, p.columns[i])[rows], t)
                        for i in eachindex(p.columns)
                )
            )
            push!(out, name => vals)
        end
    end
    return NamedTuple(out)
end

function _validate_dynamic_covariates(covariates, df, rows, t, id_val)
    isempty(covariates.dynamic) && return nothing
    issorted(t) ||
        error("Dynamic covariates require time to be sorted for each individual. Individual $(id_val) has unsorted time values.")
    n = length(rows)
    min_obs = Dict(
        ConstantInterpolation => 1,
        SmoothedConstantInterpolation => 2,
        LinearInterpolation => 2,
        QuadraticInterpolation => 3,
        LagrangeInterpolation => 2,
        QuadraticSpline => 3,
        CubicSpline => 3,
        AkimaInterpolation => 2
    )
    alt_by_req = Dict{Int, Vector{Symbol}}()
    for (itp, req) in min_obs
        push!(get!(alt_by_req, req, Symbol[]), Symbol(itp))
    end
    function _alternatives(req, n)
        opts = Symbol[]
        for (r, names) in alt_by_req
            r < req && r <= n && append!(opts, names)
        end
        return sort!(unique!(opts))
    end
    # Spline/polynomial interpolants are built on the distinct row times (see
    # _dyn_interpolant); rows sharing a time must then share the covariate value (#309, #543).
    function _check_one!(offenders, label, col, itp)
        n_nodes = n
        if itp in _DUP_TIME_UNSAFE_INTERPOLATIONS
            _, tu, conflict = _dyn_nodes(_get_col(df, col)[rows], t)
            n_nodes = length(tu)
            if conflict !== nothing
                push!(
                    offenders,
                    "Dynamic covariate $(label) uses $(Symbol(itp)) as interpolation method, which needs one value per time, but individual $(id_val) has the values $(repr(conflict[2])) and $(repr(conflict[3])) at time $(conflict[1]). Give rows with the same time (for example a dose row and an observation row) the same value, or use ConstantInterpolation, SmoothedConstantInterpolation or LinearInterpolation."
                )
            end
        end
        req = get(min_obs, itp, 1)
        if n_nodes < req
            alts = _alternatives(req, n_nodes)
            alt_str = isempty(alts) ? "none" : join(alts, ", ")
            what = itp in _DUP_TIME_UNSAFE_INTERPOLATIONS ? "distinct times" : "observations"
            push!(
                offenders,
                "Dynamic covariate $(label) uses $(Symbol(itp)) as interpolation method, this requires at least $(req) $(what) per individual. This is violated by individual $(id_val). It has only $(n_nodes) $(what). Alternatives requiring at most $(n_nodes) observations are: $(alt_str)."
            )
        end
        return nothing
    end
    params = covariates.params
    offenders = String[]
    for name in covariates.dynamic
        p = getfield(params, name)
        if p isa DynamicCovariate
            _check_one!(offenders, name, p.column, p.interpolation)
        elseif p isa DynamicCovariateVector
            for (i, itp) in enumerate(p.interpolations)
                _check_one!(offenders, "$(name).$(p.columns[i])", p.columns[i], itp)
            end
        end
    end
    if !isempty(offenders)
        error(join(offenders, " "))
    end
    return nothing
end

function _build_obs(df, rows, obs_rows, obs_cols, masked = NamedTuple())
    pairs = Pair{Symbol, Any}[]
    for col in obs_cols
        push!(pairs, col => (haskey(masked, col) ? masked[col] : _get_col(df, col))[obs_rows])
    end
    return NamedTuple(pairs)
end

# Outcome columns with a partially observed array cell. Every array cell of such a column
# becomes a `_MaskedCell`, mapped over the whole column so all individuals share its type.
_partial_cell(y) = false
_partial_cell(y::AbstractArray) = Missing <: eltype(y) && any(ismissing, y) && !all(ismissing, y)
_masked_obs_cols(df, obs_cols) = Tuple(c for c in obs_cols if hasproperty(df, c) && any(_partial_cell, _get_col(df, c)))
_masked_obs(df, obs_cols) = NamedTuple(c => map(_mask_cell, _get_col(df, c)) for c in _masked_obs_cols(df, obs_cols))
_mask_cell(y) = y
_mask_cell(y::AbstractArray) = _MaskedCell(y)

# Every solve restarts from the t0 rates, also one that the AD rules start on their own
# (Enzyme's sensitivity re-solve would otherwise begin with the end-of-solve rates).
struct _EventReset
    has_infusions::Bool
    rates::Vector{Float64}
    init_rates::Vector{Float64}
end
function (r::_EventReset)(c, u, t, integrator)
    r.has_infusions && copyto!(r.rates, r.init_rates)
    SciMLBase.u_modified!(integrator, false)
    return nothing
end

struct _EventAffect
    resets::Dict{Float64, Vector{Tuple{Int, Float64}}}
    bolus::Dict{Float64, Vector{Float64}}
    rate_deltas::Dict{Float64, Vector{Float64}}
    rates::Vector{Float64}
    ss::Union{Nothing, _SSDoses}
end
function (a::_EventAffect)(integrator)
    t = integrator.t
    a.ss === nothing || _ss_reset!(integrator, a.ss, a.rates)
    if haskey(a.resets, t)
        for (idx, val) in a.resets[t]
            integrator.u[idx] = val
        end
    end
    if haskey(a.bolus, t)
        delta = a.bolus[t]
        for j in eachindex(delta)
            dj = delta[j]
            dj == 0.0 && continue
            integrator.u[j] += dj
        end
    end
    if haskey(a.rate_deltas, t)
        delta = a.rate_deltas[t]
        for j in eachindex(delta)
            dj = delta[j]
            dj == 0.0 && continue
            a.rates[j] += dj
        end
    end
    return nothing
end
# Before a later steady-state dose: its steady state, and no infusion running.
function _ss_reset!(integrator, ss::_SSDoses, rates)
    k = findfirst(==(integrator.t), ss.times)
    k === nothing && return nothing
    u = integrator.u
    n = length(u)
    p = integrator.p isa AbstractVector ? integrator.p : ss.states
    o = length(p) - 2n * (length(ss.times) - k + 1)
    for j in 1:n
        iszero(p[o + n + j]) || (u[j] = p[o + j])
    end
    fill!(rates, 0.0)
    return nothing
end
const _NO_EVENTS_CB = PresetTimeCallback(
    Float64[], _EventAffect(Dict(), Dict(), Dict(), Float64[], nothing); initialize = _EventReset(false, Float64[], Float64[])
)

# `t0` is the individual's actual integration start (see the `tspan` construction in
# `_data_model`): only events recorded exactly there are folded into u0 / the initial
# infusion rates, every later event becomes a PresetTimeCallback at its own time.
# `layout` (from `_de_state_layout`) maps every state to its flat position; `nothing`
# falls back to one flat element per state name (all-scalar models). CMT addresses a
# flat element: an Int is the flat index (= state position for all-scalar models), a
# name is a scalar state `a` or a vector-state element `x[k]`.
function _build_callbacks(
        model, df, rows, config::DataModelConfig, t0, tend, id_val, truncated,
        layout = nothing
    )
    config.evid_col === nothing && return nothing
    model.de.de === nothing && return nothing
    evid = _get_col(df, config.evid_col)[rows]
    evt_idx = findall(!=(0), evid)
    isempty(evt_idx) && return nothing

    tvals = Float64.(_get_col(df, config.time_col)[rows][evt_idx])   # one callback type for all models
    amt = _get_col(df, config.amt_col)[rows][evt_idx]
    rate = _get_col(df, config.rate_col)[rows][evt_idx]
    cmt = _get_col(df, config.cmt_col)[rows][evt_idx]
    evid = evid[evt_idx]

    state_names = get_de_states(model.de.de)
    layout === nothing &&
        (layout = NamedTuple{Tuple(state_names)}(Tuple(1:length(state_names))))
    n_states = _de_layout_length(layout)
    ss_ii, cut, more_rows, more_times = _dose_codes(df, rows, evt_idx, config, id_val)
    flat_names = _de_flat_state_names(layout)
    Tt = eltype(tvals)
    bolus_by_time = Dict{Tt, Vector{Float64}}()
    reset_by_time = Dict{Tt, Vector{Tuple{Int, Float64}}}()
    rate_delta_by_time = Dict{Tt, Vector{Float64}}()
    init_bolus = zeros(Float64, n_states)
    init_resets = Tuple{Int, Float64}[]
    init_rate_starts = zeros(Float64, n_states)

    function _get_or_init!(dict, tkey, n)
        return get!(dict, tkey) do
            zeros(Float64, n)
        end
    end

    cmt_types = Set{DataType}()
    for v in cmt
        v === missing && continue
        push!(cmt_types, typeof(v))
    end
    if any(t -> t <: Integer, cmt_types) &&
            any(t -> (t <: AbstractString || t <: Symbol), cmt_types)
        error("CMT values must use a single style per DataFrame (all indices or all names). Mixed types were found.")
    end

    function _resolve_cmt(v)
        # Integer-valued floats (e.g. after an R import) are compartment indices.
        v isa AbstractFloat && isinteger(v) && (v = Int(v))
        if v isa Integer
            # With a vector state the flat position of a compartment depends on the
            # state lengths, so integer CMT would silently move when a length changes.
            _de_layout_has_vector(layout) && error(
                "Integer CMT ($(v)) is not supported for models with vector-valued " *
                    "states; give the compartment by name, e.g. CMT = \"$(first(flat_names))\" " *
                    "or an element such as \"$(_de_first_element_name(layout))\". " *
                    "Compartments: $(join(flat_names, ", "))."
            )
            return Int(v)
        elseif v isa Symbol || v isa AbstractString
            return _resolve_cmt_name(string(v), layout, flat_names)
        else
            error("CMT values must be Int, Symbol, or String; got $(typeof(v)).")
        end
    end

    ss_start, ss_later, ss_times = nothing, _SSDose[], Float64[]
    # ADDL doses follow as copies of their row at t + k*II
    for (i, t) in Iterators.flatten((zip(eachindex(tvals), tvals), zip(more_rows, more_times)))
        ev = evid[i]
        amt_i = Float64(amt[i])
        rate_i = Float64(rate[i])
        cmt_i = _resolve_cmt(cmt[i])
        (1 <= cmt_i <= n_states) ||
            error("CMT $(cmt_i) is out of bounds for $(n_states) ODE states.")
        # RATE only sets infusion speed; AMT sets dose direction (NONMEM convention).
        if ev == 1 && rate_i != 0.0 && amt_i != 0.0 && sign(rate_i) != sign(amt_i)
            error("Infusion event at time $(t) has AMT=$(amt_i) and RATE=$(rate_i) with opposite signs. RATE must share AMT's sign.")
        end

        t < cut[i] || continue
        if ss_ii[i] > 0 && t == tvals[i]
            amt_i != 0.0 || error("SS = 1 for individual $(id_val) needs a nonzero AMT.")
            rate_i != 0.0 && amt_i / rate_i > ss_ii[i] &&
                error("SS = 1 for individual $(id_val): the infusion (AMT/RATE = $(amt_i / rate_i)) is longer than II = $(ss_ii[i]), which is not supported.")
            rhs = map(l -> last(l.args), get_de_lines(model.de.de))
            read = Bool[any(ex -> _de_mentions(ex, Symbol(first(split(s, '[')))), rhs) for s in flat_names]
            ss = _SSDose(ss_ii[i], cmt_i, amt_i, rate_i, read)
            t == t0 ? (ss_start = ss) : (push!(ss_later, ss); push!(ss_times, t))
        end

        if ev == 1
            if rate_i == 0.0
                delta = t == t0 ? init_bolus : _get_or_init!(bolus_by_time, t, n_states)
                delta[cmt_i] += amt_i
            else
                start_delta = t == t0 ? init_rate_starts : _get_or_init!(rate_delta_by_time, t, n_states)
                start_delta[cmt_i] += rate_i
                stop_t = t + abs(amt_i / rate_i)
                if stop_t < cut[i]      # else a steady-state dose has ended it
                    stop_t > tend && push!(truncated, (id_val, t, stop_t))
                    stop_delta = _get_or_init!(rate_delta_by_time, stop_t, n_states)
                    stop_delta[cmt_i] -= rate_i
                end
            end
        elseif ev == 2
            reset_list = t == t0 ? init_resets : get!(reset_by_time, t) do
                    Tuple{Int, Float64}[]
            end
            for (c, v) in reset_list
                c == cmt_i && v != amt_i &&
                    error("Individual $(id_val) has two EVID=2 resets of compartment $(cmt_i) at time $(t) with different values ($(v) and $(amt_i)).")
            end
            push!(reset_list, (cmt_i, amt_i))
        else
            error("Unsupported EVID $(ev). Supported values are 1 (dose/infusion) and 2 (reset).")
        end
    end

    infusion_rates = zeros(Float64, n_states)
    infusion_rates .+= init_rate_starts
    init_infusion_rates = copy(infusion_rates)
    has_infusions = !isempty(rate_delta_by_time) || any(!iszero, init_infusion_rates)
    reset_rates! = _EventReset(has_infusions, infusion_rates, init_infusion_rates)
    ss = ss_start === nothing && isempty(ss_later) ? nothing :
        _SSDoses(ss_start, ss_later, ss_times, zeros(2 * n_states * length(ss_later)))
    affect! = _EventAffect(reset_by_time, bolus_by_time, rate_delta_by_time, infusion_rates, ss)

    times = unique!(
        vcat(
            collect(keys(bolus_by_time)),
            collect(keys(reset_by_time)),
            collect(keys(rate_delta_by_time))
        )
    )
    sort!(times)
    cb = isempty(times) ? nothing : PresetTimeCallback(times, affect!; initialize = reset_rates!)

    init_bolus_pairs = Tuple{Int, Float64}[]
    for i in eachindex(init_bolus)
        init_bolus[i] == 0.0 && continue
        push!(init_bolus_pairs, (i, init_bolus[i]))
    end
    resets_out = isempty(init_resets) ? nothing : init_resets
    bolus_out = isempty(init_bolus_pairs) ? nothing : init_bolus_pairs
    (cb === nothing && resets_out === nothing && bolus_out === nothing) && return nothing
    ss_start !== nothing && resets_out !== nothing &&
        error("SS = 1 together with a reset (EVID = 2) at the start is not supported (individual $(id_val)).")
    return EventCallbacks(
        cb, infusion_rates, init_infusion_rates, resets_out, bolus_out, times,
        _cf_f64keys(bolus_by_time), _cf_f64keys(reset_by_time),
        _cf_f64keys(rate_delta_by_time), ss
    )
end

# SS and ADDL of one individual. Per event row the interval of its steady state (0: none) and the
# time of the next steady-state dose, from which on the row has no effect; then the row positions
# and times of the further doses.
function _dose_codes(df, rows, evt_idx, config, id_val)
    n = length(evt_idx)
    ss_ii, cut = zeros(n), fill(Inf, n)
    more_rows, more_times = Int[], Float64[]
    (config.ss_col === nothing && config.addl_col === nothing) &&
        return ss_ii, cut, more_rows, more_times
    read(col) = col === nothing ? zeros(n) :
        Float64.(coalesce.(_get_col(df, col)[rows][evt_idx], 0))
    ss, ii, addl = read(config.ss_col), read(config.ii_col), read(config.addl_col)
    tvals = Float64.(_get_col(df, config.time_col)[rows])
    evid = _get_col(df, config.evid_col)[rows]
    for (i, r) in enumerate(evt_idx)
        t = tvals[r]
        at = "individual $(id_val) at time $(t)"
        (ss[i] == 0 || (ss[i] == 99 && ii[i] == 0) || ss[i] == 1) ||
            error("SS = $(ss[i]) for $(at) is not supported. Use SS = 1 with II > 0, or SS = 0.")
        (isinteger(addl[i]) && addl[i] >= 0) || error("ADDL must be a nonnegative integer; got $(addl[i]) for $(at).")
        (ss[i] == 1 || addl[i] > 0) || continue
        evid[r] == 1 || error("SS = 1 and ADDL > 0 belong on dose rows (EVID = 1); $(at) has EVID = $(evid[r]).")
        ii[i] > 0 || error("SS = 1 or ADDL > 0 needs II > 0; $(at) has II = $(ii[i]).")
        ss[i] == 1 && (ss_ii[i] = ii[i])
        for k in 1:Int(addl[i])
            s = t + k * ii[i]
            # 3 * 0.7 is not 2.1: a row at the same time up to rounding gives the time
            j = findfirst(x -> isapprox(x, s; rtol = 0, atol = 8 * eps(max(abs(t), abs(s)))), tvals)
            push!(more_rows, i)
            push!(more_times, j === nothing ? s : tvals[j])
        end
    end
    times = tvals[evt_idx]
    for i in findall(>(0), ss_ii), j in 1:n
        j != i && times[j] == times[i] && ss_ii[j] > 0 &&
            error("Individual $(id_val) has two doses with SS = 1 at time $(times[i]). Only one is supported.")
        (times[j], j) < (times[i], i) && (cut[j] = min(cut[j], times[i]))
    end
    return ss_ii, cut, more_rows, more_times
end

function _de_first_element_name(layout::NamedTuple)
    for (n, idx) in Base.pairs(layout)
        idx isa Integer || return string(n, "[1]")
    end
    return string(first(keys(layout)))
end

# Flat index of a named CMT: a scalar state `a` or an element `x[k]` of a vector state.
function _resolve_cmt_name(str::AbstractString, layout::NamedTuple, flat_names)
    sym = Symbol(str)
    if haskey(layout, sym)
        idx = layout[sym]
        idx isa Integer && return Int(idx)
        error(
            "CMT $(str) refers to the vector-valued state $(str) (length " *
                "$(length(idx))). Dose into one element, e.g. CMT = \"$(str)[1]\". " *
                "Available compartments: $(join(flat_names, ", "))."
        )
    end
    m = match(r"^(.+)\[\s*(\d+)\s*\]$", str)
    if m !== nothing
        base = Symbol(m.captures[1])
        k = parse(Int, m.captures[2])
        if haskey(layout, base)
            idx = layout[base]
            idx isa Integer && error(
                "CMT $(str): state $(base) is scalar; use CMT = \"$(base)\"."
            )
            1 <= k <= length(idx) || error(
                "CMT $(str): element $(k) is out of range 1:$(length(idx)) of state $(base)."
            )
            return Int(idx[k])
        end
    end
    return error("CMT $(str) does not match any state. Available states: $(join(flat_names, ", ")).")
end

@inline function _apply_initial_events!(u0, callbacks::EventCallbacks)
    callbacks.init_resets !== nothing && @inbounds for (idx, val) in callbacks.init_resets
        u0[idx] = val
    end
    callbacks.init_bolus !== nothing && @inbounds for (idx, val) in callbacks.init_bolus
        u0[idx] += val
    end
    _has_infusions(callbacks) && copyto!(callbacks.infusion_rates, callbacks.init_infusion_rates)
    return u0
end

# The `affect!` closure mutates `infusion_rates` in place during integration, so two
# concurrent solves of one individual corrupt each other (#308). Callers that may run
# in parallel take a private copy; deepcopy keeps the struct field and the closure's
# captured buffer pointing at the same new vector.
@inline _private_event_callbacks(::Nothing) = nothing
_private_event_callbacks(e::EventCallbacks) = _has_infusions(e) || _has_ss(e) ? deepcopy(e) : e
# Without infusions the rates stay zero and are never written, so the schedule can be shared.
_has_infusions(e::EventCallbacks) = !isempty(e.rate_delta_by_time) || any(!iszero, e.init_infusion_rates)

# Non-DE models ignore event rows, so their RE levels come from observation rows only.
_re_rows(model, rows, obs_rows) = (model.de.de === nothing && !isempty(obs_rows)) ? obs_rows : rows

# called for every individual: compiled once with the package, as `_build_individual`
function _build_re_groups(model, df, rows)
    @nospecialize
    groups = get_re_groups(model.random.random)
    re_names = get_re_names(model.random.random)
    pairs = Pair{Symbol, Any}[]
    for name in re_names
        col = getfield(groups, name)
        vals = unique(_get_col(df, col)[rows])
        push!(pairs, name => vals)
    end
    return NamedTuple(pairs)
end

@light function _build_re_group_info(model, df, individuals, row_groups::RowGroups, re_correlation = nothing)
    re_names = get_re_names(model.random.random)
    isempty(re_names) && re_correlation !== nothing &&
        error("re_correlation needs a model with random effects.")
    isempty(re_names) &&
        return REGroupInfo(NamedTuple(), NamedTuple(), NamedTuple(), NamedTuple(), nothing)
    re_groups = get_re_groups(model.random.random)
    values_pairs = Pair{Symbol, Any}[]
    index_pairs = Pair{Symbol, Any}[]
    index_by_individual_pairs = Pair{Symbol, Any}[]
    representative_row_pairs = Pair{Symbol, Any}[]
    for re in re_names
        col = getfield(re_groups, re)
        gcol = _get_col(df, col)
        values = Vector{eltype(gcol)}()
        index_by_row = Vector{Int}(undef, length(gcol))
        representative_rows = Int[]
        idx_map = Dict{eltype(gcol), Int}()
        for i in eachindex(gcol)
            g = gcol[i]
            idx = get(idx_map, g, 0)
            if idx == 0
                push!(values, g)
                idx = length(values)
                idx_map[g] = idx
                push!(representative_rows, i)
            end
            index_by_row[i] = idx
        end
        level_ids_all = Vector{Vector{Int}}(undef, length(individuals))
        level_ids_obs = Vector{Vector{Int}}(undef, length(individuals))
        unique_pos_all = Vector{Vector{Int}}(undef, length(individuals))
        unique_pos_obs = Vector{Vector{Int}}(undef, length(individuals))
        for ind_idx in eachindex(individuals)
            ind = individuals[ind_idx]
            obs_rows = row_groups.obs_rows[ind_idx]
            rows = _re_rows(model, row_groups.rows[ind_idx], obs_rows)
            level_ids_all_i = index_by_row[rows]
            level_ids_obs_i = index_by_row[obs_rows]
            g = getfield(ind.re_groups, re)
            unique_levels = g isa AbstractVector ? g : [g]
            unique_pos_map = Dict{Int, Int}()
            for (pos, level) in enumerate(unique_levels)
                unique_pos_map[idx_map[level]] = pos
            end
            unique_pos_all_i = Vector{Int}(undef, length(level_ids_all_i))
            unique_pos_obs_i = Vector{Int}(undef, length(level_ids_obs_i))
            @inbounds for k in eachindex(level_ids_all_i)
                unique_pos_all_i[k] = unique_pos_map[level_ids_all_i[k]]
            end
            @inbounds for k in eachindex(level_ids_obs_i)
                unique_pos_obs_i[k] = unique_pos_map[level_ids_obs_i[k]]
            end
            level_ids_all[ind_idx] = level_ids_all_i
            level_ids_obs[ind_idx] = level_ids_obs_i
            unique_pos_all[ind_idx] = unique_pos_all_i
            unique_pos_obs[ind_idx] = unique_pos_obs_i
        end
        push!(values_pairs, re => values)
        push!(index_pairs, re => index_by_row)
        push!(
            index_by_individual_pairs,
            re => REIndividualRowIndex(
                level_ids_all, level_ids_obs, unique_pos_all, unique_pos_obs
            )
        )
        push!(representative_row_pairs, re => representative_rows)
    end
    values_nt = NamedTuple(values_pairs)
    index_nt = NamedTuple(index_pairs)
    index_by_individual_nt = NamedTuple(index_by_individual_pairs)
    representative_row_nt = NamedTuple(representative_row_pairs)
    cache = _build_laplace_re_cache(model, individuals, values_nt, re_correlation)
    return REGroupInfo(
        values_nt, index_nt, index_by_individual_nt, representative_row_nt, cache
    )
end

@light function _build_pairing(individuals, model)
    n = length(individuals)
    n == 0 && return PairingInfo(Int[], Vector{Vector{Int}}())
    uf = UnionFind(n)
    re_names = get_re_names(model.random.random)
    for re in re_names
        seen = Dict{Any, Int}()
        for i in 1:n
            g = getfield(individuals[i].re_groups, re)
            if g isa AbstractVector
                for gv in g
                    if haskey(seen, gv)
                        _uf_union!(uf, i, seen[gv])
                    else
                        seen[gv] = i
                    end
                end
            else
                if haskey(seen, g)
                    _uf_union!(uf, i, seen[g])
                else
                    seen[g] = i
                end
            end
        end
    end
    batch_ids = [_uf_find(uf, i) for i in 1:n]
    batches_dict = Dict{Int, Vector{Int}}()
    for i in 1:n
        push!(get!(batches_dict, batch_ids[i], Int[]), i)
    end
    batches = collect(values(batches_dict))
    return PairingInfo(_batch_positions!(batch_ids, batches), batches)
end

# Union-find roots are individual indices; relabel them as positions in `batches`.
function _batch_positions!(batch_ids::Vector{Int}, batches::Vector{Vector{Int}})
    for (k, b) in enumerate(batches), i in b
        batch_ids[i] = k
    end
    return batch_ids
end

@light function _build_laplace_re_cache(model, individuals, values_nt, re_correlation = nothing)
    re_names = get_re_names(model.random.random)
    isempty(re_names) && return nothing
    nre = length(re_names)
    re_index = Vector{LaplaceREIndex}(undef, nre)
    for (ri, re) in enumerate(re_names)
        levels = getfield(values_nt, re)
        idx_map = Dict{eltype(levels), Int}()
        for (i, v) in enumerate(levels)
            idx_map[v] = i
        end
        re_index[ri] = LaplaceREIndex(levels, idx_map)
    end
    ind_level_ids = Vector{Vector{Vector{Int}}}(undef, length(individuals))
    for i in eachindex(individuals)
        ind = individuals[i]
        ids_by_re = Vector{Vector{Int}}(undef, nre)
        for (ri, re) in enumerate(re_names)
            idx_map = re_index[ri].level_to_index
            g = getfield(ind.re_groups, re)
            if g isa AbstractVector
                ids = Vector{Int}(undef, length(g))
                @inbounds for k in eachindex(g)
                    ids[k] = idx_map[g[k]]
                end
            else
                ids = Int[idx_map[g]]
            end
            ids_by_re[ri] = ids
        end
        ind_level_ids[i] = ids_by_re
    end
    dims = Vector{Int}(undef, nre)
    is_scalar = BitVector(undef, nre)
    if !isempty(individuals)
        fe = model.fixed.fixed
        θ0 = get_θ0_untransformed(fe)
        model_funs = get_model_funs(model)
        helpers = get_helper_funs(model)
        dists_builder = create_random_effect_distribution(model.random.random)
        const_cov = individuals[1].const_cov
        dists = dists_builder(θ0, const_cov, model_funs, helpers)
        for (ri, re) in enumerate(re_names)
            dist = getproperty(dists, re)
            is_scalar[ri] = dist isa Distributions.UnivariateDistribution
            dims[ri] = is_scalar[ri] ? 1 : length(dist)
            dims[ri] == 0 && error("Random effect $(re) has zero dimension.")
        end
    else
        fill!(dims, 0)
        fill!(is_scalar, true)
    end
    # Concrete-typed Float64 template with one level per RE group. It is also the η
    # template in the common case where every individual has exactly one RE level per RE
    # group (e.g. column=:ID).
    # Used by `_build_eta_ind` to avoid Pair{Symbol,Any}[] boxing on the hot path.
    row_template = if isempty(individuals)
        nothing
    else
        # Only univariate REs become a scalar component. A length-1 multivariate
        # RE (e.g. 1-D MvNormal) keeps a 1-vector component so its logpdf is fed a
        # vector.
        ComponentArray(
            NamedTuple(
                Pair{Symbol, Any}[
                    re => (is_scalar[ri] ? 0.0 : zeros(dims[ri])) for (ri, re) in enumerate(re_names)
                ]
            )
        )
    end
    one_level = all(ids_by_re -> all(ids -> length(ids) == 1, ids_by_re), ind_level_ids)
    eta_template = one_level ? row_template : nothing
    eta_templates = if eta_template === nothing && !isempty(individuals)
        # Same shapes as the NamedTuple `build_eta_individual` assembled per call before
        # #582: one level gives a scalar or a vector, several give a vector of them.
        by_sig = Dict{Vector{Int}, Any}()
        templates = map(ind_level_ids) do ids_by_re
            get!(by_sig, length.(ids_by_re)) do
                nt_pairs = Pair{Symbol, Any}[]
                for (ri, re) in enumerate(re_names)
                    n = length(ids_by_re[ri])
                    z = is_scalar[ri] ? 0.0 : zeros(dims[ri])
                    push!(nt_pairs, re => (n == 1 ? z : [copy(z) for _ in 1:n]))
                end
                ComponentArray(NamedTuple(nt_pairs))
            end
        end
        identity.(templates)   # concrete eltype when all individuals share a signature
    else
        nothing
    end
    return LaplaceRECache(
        re_names, dims, is_scalar, ind_level_ids, re_index, eta_template, eta_templates,
        row_template,
        re_correlation === nothing ? nothing :
            _build_re_correlation(model, _as_namedtuple(re_correlation), values_nt, ind_level_ids)
    )
end

function _build_re_correlation(model, re_correlation, values_nt, ind_level_ids)
    types = get_re_types(model.random.random)
    re_correlation isa NamedTuple && !isempty(re_correlation) ||
        error("re_correlation must be a NamedTuple with one entry per correlated random effect, e.g. (; a = (levels, K)).")
    length(ind_level_ids) >= 2 || error("re_correlation needs at least two individuals.")
    other = [re for re in keys(types) if !(types[re] in _EDGE_FREE_RE_TYPES)]
    isempty(other) ||
        error("re_correlation cannot be combined with the random effect(s) $(join(["$(re) ($(types[re]))" for re in other], ", ")): mixtures and distributions with a support edge or a kink are integrated without the correlation. Supported beside a correlated effect: $(join(_EDGE_FREE_RE_TYPES, ", ")).")
    out = Dict{Symbol, _RECorrelation}()
    for (re, spec) in Base.pairs(re_correlation)
        haskey(types, re) ||
            error("re_correlation: $(re) is not a random effect of the model. Random effects: $(join(keys(types), ", ")).")
        types[re] === :Normal ||
            error("re_correlation: $(re) must be a scalar Normal random effect; its distribution is $(types[re]).")
        (spec isa Union{Tuple, AbstractVector} && length(spec) == 2 && spec[1] isa AbstractVector && spec[2] isa AbstractMatrix{<:Real}) ||
            error("re_correlation: the entry of $(re) must be (levels, K), a vector of levels and a matrix with one row per level in the same order.")
        levels, K = collect(spec[1]), Matrix{Float64}(spec[2])
        size(K) == (length(levels), length(levels)) ||
            error("re_correlation: K of $(re) has size $(size(K)), but there are $(length(levels)) levels.")
        allunique(levels) || error("re_correlation: the levels of $(re) contain duplicates.")
        all(isfinite, K) && isapprox(K, K'; rtol = 1.0e-10) ||
            error("re_correlation: K of $(re) must be symmetric with finite entries.")
        K = (K .+ K') ./ 2
        isposdef(Symmetric(K)) ||
            error("re_correlation: K of $(re) is not positive definite. Levels with identical rows (clones, repeated locations) must share one level.")
        vals = getfield(values_nt, re)
        pos = indexin(vals, levels)
        any(isnothing, pos) &&
            error("re_correlation: level(s) $(join(repr.(first(vals[isnothing.(pos)], 10)), ", ")) of $(re) occur in the data but not in `levels` (compared by value and type of number or string).")
        ri = findfirst(==(re), collect(keys(values_nt)))
        length(unique(Iterators.flatten(ids[ri] for ids in ind_level_ids))) == length(vals) ||
            error("re_correlation: some levels of $(re) have no observation row; remove their rows.")
        # The marginal distribution of the levels with data: the other rows of K drop out.
        c = cholesky(Symmetric(K[pos, pos]))
        out[re] = _RECorrelation(inv(c) - I, logdet(c), levels, K)
    end
    return out
end

@inline function _re_corr(dm::DataModel)
    cache = dm.re_group_info.laplace_cache
    return cache === nothing ? nothing : cache.re_corr
end

# The one refusal of everything that treats the levels of a random effect as independent.
function _check_re_correlation(dm::DataModel, what)
    _re_corr(dm) === nothing && return nothing
    throw(
        ArgumentError(
            "$(what) does not support `re_correlation` (known correlation between the levels of " *
                "$(join(sort!(collect(keys(_re_corr(dm)))), ", "))) and would ignore it. It is supported by Laplace " *
                "and FOCEI fits, their Wald UQ (vcov = :hessian), the profile UQ of Laplace fits, and Pooled. Rebuild the DataModel " *
                "without re_correlation for independent levels."
        )
    )
end

# One individual with its observation rows, from the constants `q` of the loop in the constructor. Not specialized,
# so that it is compiled once with the package and not for every model: the constructor itself is interpreted.
function _build_individual(model, df, config, q, id, rows, bad_ids, bad_tmin, truncated_infusions)
    @nospecialize
    (; time_col, evid_col, obs_cols, t0) = config
    (; cov, include_t, masked_obs, scored_outcomes, time_offsets, off_min, off_max, tqueries, de_dyn, de_times, fdyn_q) = q
    tvals = _get_col(df, time_col)[rows]
    _validate_dynamic_covariates(cov, df, rows, tvals, id)
    if evid_col === nothing
        obs_rows = rows
    else
        evid = _get_col(df, evid_col)[rows]
        obs_rows = rows[findall(==(0), evid)]
    end
    obs = _build_obs(df, rows, obs_rows, obs_cols, masked_obs)
    vary = _build_vary_cov(cov, df, rows, obs_rows, time_col, include_t)
    scored_outcomes === nothing ||
        (vary = merge(vary, NamedTuple{(_SCORED_KEY,)}((_scored_rows(obs, scored_outcomes),))))
    dyn = _build_dyn_cov(cov, df, rows, time_col)
    series = IndividualSeries(obs, vary, dyn)
    const_cov = _build_const_cov(cov, df, rows)
    # Integration start defaults to `t0` (0.0) so the initial conditions are applied
    # at t = 0 even when the first observation is later; `t0 = nothing` recovers the
    # legacy behaviour of starting at the first data time. The lower bound is never
    # raised above the data (extended down to `t0`, not truncated).
    lo = minimum(tvals)
    start = t0 === nothing ? lo : min(oftype(lo, t0), lo)
    tmax = isempty(time_offsets) ? maximum(tvals) : maximum(tvals) + maximum(time_offsets)
    # Formula times known now are checked per outcome on the observation rows where
    # that outcome is observed (#512); on the others the formulas clamp them into the
    # span. Only a time before the actual integration start is invalid; later times
    # extend the span, so the solution is not extrapolated past its end (#533).
    if !isempty(tqueries) && !isempty(obs_rows)
        q_lo, q_hi, q_y = _formula_query_range(
            tqueries, df, obs_rows, vary, dyn, _get_col(df, time_col)[obs_rows], const_cov
        )
        if q_lo < start
            push!(bad_ids, id)
            bad_tmin[id] = (q_lo, float(start), q_y)
        end
        tmax = max(tmax, q_hi)
    end
    tspan = isempty(time_offsets) && isempty(tqueries) ? (start, tmax) : (float(start), float(tmax))
    # Flat state layout for CMT mapping (vector states occupy several elements);
    # `nothing` when there are no events or the initial state cannot be probed.
    layout = (evid_col === nothing || model.de.de === nothing) ? nothing :
        _de_state_layout(model, const_cov)
    callbacks = _build_callbacks(
        model, df, rows, config, tspan[1], tspan[2], id,
        truncated_infusions, layout
    )
    _has_ss(callbacks) && _de_reads_time(model.de.de) &&
        error("SS = 1 needs a @DifferentialEquation that does not read t (also not in switches such as ifelse(t > tlag, ...) or through covariates w(t)).")
    if !isempty(de_dyn) && tspan[1] < minimum(tvals) && off_min >= 0
        error("The integration starts at t0 = $(tspan[1]) for individual $(id), before the first row at t = $(minimum(tvals)), but the dynamic covariate(s) $(join(de_dyn, ", ")) used in @DifferentialEquation cannot be extrapolated before that row. Pass t0 = nothing to start at the first row, or add a covariate row at t = $(tspan[1]).")
    end
    if !isempty(de_dyn) && tspan[1] < minimum(tvals)
        error("Formulas request times earlier than the dynamic covariate support for individual $(id): the integration span starts at t=$(tspan[1]) (smallest formula time offset $(off_min)), but the dynamic covariate(s) $(join(de_dyn, ", ")) used in @DifferentialEquation are only supported on [$(minimum(tvals)), $(maximum(tvals))] and cannot be extrapolated. Add covariate rows covering t=$(tspan[1]), or change the formula offset (or t0) so that the integration starts at or after $(minimum(tvals)).")
    end
    if !isempty(de_dyn) && tspan[2] > maximum(tvals)
        error("Formulas request times later than the dynamic covariate support for individual $(id): the integration span ends at t=$(tspan[2]) (largest formula time offset $(off_max)), but the dynamic covariate(s) $(join(de_dyn, ", ")) used in @DifferentialEquation are only supported on [$(minimum(tvals)), $(maximum(tvals))] and cannot be extrapolated. Add covariate rows covering t=$(tspan[2]), or change the formula offset so that the integration ends at or before $(maximum(tvals)).")
    end
    if !isempty(fdyn_q) && !isempty(obs_rows)
        tobs_f = _get_col(df, time_col)[obs_rows]
        for (y, names, offs, all_rows) in fdyn_q
            ycol = _get_col(df, y)
            ks = [k for k in eachindex(obs_rows) if all_rows || !ismissing(ycol[obs_rows[k]])]
            isempty(ks) && continue
            lo_f = minimum(tobs_f[ks]) + minimum(offs)
            hi_f = maximum(tobs_f[ks]) + maximum(offs)
            if lo_f < minimum(tvals) || hi_f > maximum(tvals)
                error("Formulas request the dynamic covariate(s) $(join(names, ", ")) at shifted times outside their support for individual $(id): on the rows where outcome $(y) is observed the shifted calls reach [$(lo_f), $(hi_f)], but the covariates are only supported on [$(minimum(tvals)), $(maximum(tvals))] and cannot be extrapolated. Add covariate rows covering these times, or change the time shift in @formulas.")
            end
        end
    end
    # Every dynamic-covariate knot is a kink (linear) or jump (constant) in the DE
    # right-hand side; the adaptive controller only respects it if told (#309).
    tstops = isempty(de_dyn) ? Float64[] :
        Float64[x for x in sort(unique(tvals)) if tspan[1] <= x <= tspan[2]]
    # not cut at the span: plots and simulations can be longer
    isempty(de_times) || (tstops = sort!(unique!(vcat(tstops, de_times))))
    knots = _dyn_knots(cov, df, rows, tvals, de_dyn)
    re_groups = _build_re_groups(model, df, _re_rows(model, rows, obs_rows))
    cb_times = callbacks !== nothing ? callbacks.all_times : Float64[]
    saveat = _build_saveat(df, rows, obs_rows, time_col, config, time_offsets, cb_times; tspan)
    return Individual(series, const_cov, callbacks, tspan, re_groups, saveat, tstops, knots), obs_rows
end

"""
    DataModel(model, df; primary_id, time_col, evid_col, amt_col, rate_col, cmt_col,
              serialization) -> DataModel

Construct a [`DataModel`](@ref) by pairing a [`Model`](@ref) with a `DataFrame`.

Performs validation: schema checks, time-column covariate declaration,
constant-covariate constancy, random-effect group uniqueness, dynamic-covariate
observation counts, and saveat-mode resolution.

# Arguments
- `model::Model`: the compiled model (from `@Model`).
- `df`: a `DataFrame`, or any Tables.jl-compatible table (a column `NamedTuple`, a
  `CSV.File`, an R `data.frame` passed through JuliaConnectoR, ...), containing all
  required columns. Non-`DataFrame` tables are materialized into a `DataFrame`.

# Keyword Arguments
- `primary_id::Union{Nothing, Symbol} = nothing`: primary individual-grouping column.
  Defaults to the single random-effect grouping column when only one exists.
- `time_col::Symbol = :TIME`: name of the time column.
- `evid_col::Union{Nothing, Symbol} = nothing`: EVID column name. When set, enables
  PKPD event handling (boluses, infusions, resets). Rows with EVID=0 are observations;
  EVID=1 are dose events; EVID=2 are reset events.
- `amt_col::Symbol = :AMT`: AMT column (dose amounts, used when `evid_col` is set).
- `rate_col::Symbol = :RATE`: RATE column (infusion rates, used when `evid_col` is set).
- `addl_col = nothing`: column with the number of further doses like the one of the row
  (same amount, rate and compartment at `t + k * II`, `k = 1, ..., ADDL`).
- `ss_col = nothing`: column with the steady-state flag. `SS = 1` with `II > 0` sets the states at
  the time of the dose to the steady state of repeating that dose every `II`, before the dose is
  given. Earlier doses no longer count: running infusions and pending `ADDL` doses end there. `SS = 0`, or `SS = 99` with `II = 0`, means none.
- `ii_col = nothing`: column with the dosing interval, needed by `addl_col` and `ss_col`.
- `cmt_col::Symbol = :CMT`: CMT column (compartment index or name, used when `evid_col` is set).
- `t0::Union{Nothing, Real} = 0.0`: integration start time. Each individual's
  integration starts at `min(t0, first row time)`, so rows before `t0` move the start
  (and the initial conditions) to that row. `nothing` starts each individual's
  integration at its first data time.
- `serialization::SciMLBase.EnsembleAlgorithm = EnsembleSerial()`: stored in the
  configuration and used as the default of [`simulate_data_model`](@ref). It does not set
  how `loglikelihood` and `fit_model` evaluate individuals: they take their own
  `serialization` keyword (default `EnsembleThreads()`).
- `weights::Union{Nothing, Symbol} = nothing`: column of per-individual likelihood
  weights. Each individual contributes `w * log p(y_i | θ)` to the objective. The column
  must be constant within each individual, finite and nonnegative with at least one
  positive value, and equal within each batch of individuals that share a random-effect
  level. Weights are not normalized. They are sampling weights: with a weight that counts
  identical individuals the sandwich standard errors are too large. See [`get_weights`](@ref).
- `re_correlation = nothing`: known correlation (or relationship) matrix between the levels of
  random effects, `(; a = (levels, K))` with one entry per correlated effect: the levels of
  `a` have the covariance `σ_a^2 K`, row `k` of the symmetric positive definite `K` belonging to
  `levels[k]`. `levels` may contain levels without data. For scalar `Normal` effects, with `Laplace`, `FOCEI`,
  `Pooled` and `PooledMap`; everything that needs independent levels raises an error. All individuals form one
  batch. Unless the effect follows `K` exactly, add a second, independent effect on the same column.
- `likelihood_weights::Union{Nothing, Symbol} = nothing`: column of per-individual
  conditional-likelihood weights `v_i`. The objective becomes
  `Σ_b w_b log ∫ Π_{i∈b} p(y_i | η, θ)^{v_i} p(η | θ) dη`: each individual's conditional
  likelihood is raised to the power `v_i` inside the random-effects integral, the
  random-effect density is not weighted. Unlike `weights`, the values may differ between
  individuals that share a random-effect level. The column must be constant within each
  individual, finite and nonnegative with at least one positive value. Both keywords can be
  combined. SAEM/MCEM apply `v_i` in the M-step only, MCMC rejects it. See
  [`get_likelihood_weights`](@ref).

Every column keyword also accepts a `String` (`time_col = "TIME"`), which is convenient
from the Python and R bindings.
"""
DataModel(model, df; kwargs...)

@once function DataModel(
        model,
        df;
        primary_id::Union{Nothing, Symbol, AbstractString} = nothing,
        time_col::Union{Symbol, AbstractString} = :TIME,
        evid_col::Union{Nothing, Symbol, AbstractString} = nothing,
        amt_col::Union{Symbol, AbstractString} = :AMT,
        rate_col::Union{Symbol, AbstractString} = :RATE,
        cmt_col::Union{Symbol, AbstractString} = :CMT,
        ss_col::Union{Nothing, Symbol, AbstractString} = nothing,
        ii_col::Union{Nothing, Symbol, AbstractString} = nothing,
        addl_col::Union{Nothing, Symbol, AbstractString} = nothing,
        t0::Union{Nothing, Real} = 0.0,
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleSerial(),
        weights::Union{Nothing, Symbol, AbstractString} = nothing,
        likelihood_weights::Union{Nothing, Symbol, AbstractString} = nothing,
        re_correlation::Union{Nothing, NamedTuple, AbstractDict} = nothing
    )
    model isa Model ||
        error("DataModel expects a Model built with @Model as its first argument; got $(typeof(model)). Check the argument order: DataModel(model, df; ...).")
    _check_serialization(serialization)
    df = _as_dataframe(df)
    primary_id = _as_symbol(primary_id)
    time_col = _as_symbol(time_col)
    evid_col = _as_symbol(evid_col)
    amt_col = _as_symbol(amt_col)
    rate_col = _as_symbol(rate_col)
    cmt_col = _as_symbol(cmt_col)
    ss_col = _as_symbol(ss_col)
    ii_col = _as_symbol(ii_col)
    addl_col = _as_symbol(addl_col)
    weights_col = _as_symbol(weights)
    lik_weights_col = _as_symbol(likelihood_weights)
    # A non-finite integration start otherwise reaches the ODE solver internals (#220).
    (t0 === nothing || isfinite(t0)) ||
        error("t0 must be a finite time or `nothing`; got $(t0).")
    if primary_id === nothing
        re_groups = get_re_groups(model.random.random)
        re_cols = unique([getfield(re_groups, n) for n in get_re_names(model.random.random)])
        if length(re_cols) == 1
            primary_id = re_cols[1]
        elseif isempty(re_cols)
            error("DataModel needs primary_id=... for a model without random effects: there is no grouping column to infer the individual grouping from.")
        else
            error("DataModel needs a primary_id when multiple random-effect grouping columns exist ($(re_cols)). Choose one of these columns as primary_id=... to select the individual grouping.")
        end
    end

    obs_cols = collect(get_formulas_meta(model.formulas.formulas).obs_names)
    solver_cfg = get_solver_config(model)
    saveat_mode = solver_cfg.saveat_mode
    saveat_mode in (:dense, :saveat, :auto) ||
        error("Unknown saveat_mode $(saveat_mode). Use :dense, :saveat, or :auto.")
    include_t = model.de.de !== nothing
    state_names = model.de.de === nothing ? Symbol[] : get_de_states(model.de.de)
    signal_names = model.de.de === nothing ? Symbol[] : get_de_signals(model.de.de)
    (time_offsets, requires_dense) = get_formulas_time_offsets(
        model.formulas.formulas, state_names, signal_names
    )
    saveat_mode = saveat_mode == :auto ? (requires_dense ? :dense : :saveat) : saveat_mode
    config = DataModelConfig(
        primary_id, time_col, evid_col, amt_col, rate_col,
        cmt_col, ss_col, ii_col, addl_col, obs_cols, serialization, saveat_mode, t0, weights_col
    )
    _validate_schema(model, df, config)
    # Event dictionaries, callbacks and tspan expect Float64 times.
    if eltype(_get_col(df, time_col)) !== Float64
        df[!, time_col] = Float64.(_get_col(df, time_col))
    end
    _validate_observed_markov_coarsed_usage(model, df, config)

    cov = model.covariates.covariates
    _validate_time_col_covariate(model, config)
    _validate_re_group_missing(model, df)
    _info_numeric_re_group_levels(model, df)
    _validate_re_group_constants(model, df, cov)
    _validate_constant_covariates_primary(model, df, primary_id, cov)
    _validate_re_dist_covariates(model, cov)
    _validate_re_group_within_primary(model, df, config)
    _validate_re_group_identifiability(model, df, config)
    _validate_prede_random_effects(model, df, primary_id)
    if saveat_mode != :dense && requires_dense
        error("Formulas include time offsets that are not `t + c` or `t - c` with c a number or a ratio of numbers (e.g. `1/4`) for DE states/signals. Use saveat_mode=:dense or write the offsets in that form.")
    end
    # Dynamic covariates used inside the DE are interpolated over an individual's row
    # times only, so the integration span must not start below that support.
    de_fun_syms = model.de.de === nothing ? Symbol[] : get_de_meta(model.de.de).fun_syms
    de_dyn = sort!(collect(intersect(Set(cov.dynamic), Set(de_fun_syms))))
    # Formula calls of dynamic covariates at shifted times (`w(t + c)`) must stay
    # inside the covariate support as well. Guarded calls (`t >= 1 ? w(t - 1) : ...`)
    # are skipped: they need not run on every row.
    # Checked per outcome on the rows where it is scored; on the other rows the formulas
    # clamp the time into the support (#567).
    fir = model.formulas.formulas.ir
    fdyn_q = _dyn_cov_offset_queries(fir, cov.dynamic)
    # Per-row scored flags for parameter-dependent formula times (`_de_query_param`).
    scored_outcomes = _has_param_time_queries(model) ?
        [(y, all_rows) for (y, _, all_rows) in _outcome_exprs(fir)] : nothing
    off_min = isempty(time_offsets) ? 0.0 : minimum(time_offsets)
    off_max = isempty(time_offsets) ? 0.0 : maximum(time_offsets)
    tqueries = _formula_time_queries(model, state_names, signal_names, cov)
    keys_sorted, groups = _group_indices(df, primary_id)
    masked_obs = _masked_obs(df, obs_cols)
    individuals = Vector{Individual}(undef, length(groups))
    obs_groups = Vector{Vector{Int}}(undef, length(groups))

    bad_ids = Any[]
    bad_tmin = Dict{Any, Tuple{Float64, Float64, Symbol}}()
    truncated_infusions = Tuple{Any, Any, Any}[]
    de_times = Float64[]
    model.de.de === nothing || foreach(ln -> _de_literal_times!(de_times, ln), get_de_lines(model.de.de))
    q = (; cov, include_t, masked_obs, scored_outcomes, time_offsets, off_min, off_max, tqueries, de_dyn, de_times, fdyn_q)
    for (i, rows) in enumerate(groups)
        individuals[i], obs_groups[i] =
            _build_individual(model, df, config, q, keys_sorted[i], rows, bad_ids, bad_tmin, truncated_infusions)
    end

    if !isempty(truncated_infusions)
        details = join(["$(id): dose at t=$(t0i) stops at t=$(st)" for (id, t0i, st) in truncated_infusions], ", ")
        @warn "Infusion stop time is after the end of the integration span ($(details)): the data cover only part of the infusion, so less than AMT is delivered within the span (the dose is truncated at the span end). Formula times after the span end (closed-form solutions, and plotting, prediction and simulation) use the infusion up to its stop time. Extend the observation times (or t0/formula offsets) past the infusion end if the fit should see the full dose."
    end

    if !isempty(bad_ids)
        details = join(["$(id) => $(bad_tmin[id][1]) (start t=$(bad_tmin[id][2]), outcome $(bad_tmin[id][3]))" for id in bad_ids], ", ")
        error("Formulas request times earlier than the start of the integration for individual ids: $(details). This would require to calculate the value of the ODE solution prior to the initial conditions. Change the offset in your model, pass an earlier t0, or remove the observations of that outcome at the times t_k for which the formula time (e.g. t_k - offset) is before the integration start.")
    end

    # Narrow the element type (individuals of a homogeneous dataset share one concrete
    # Individual type). Keeps downstream field access (`ind.const_cov`, `ind.series`, ...)
    # type-stable, which Enzyme reverse mode requires: dynamic getfield on the abstract
    # eltype routes through Enzyme's runtime fallback, which cannot shadow-accumulate
    # into immutable structs (`setfield!: immutable struct ... cannot be changed`).
    # A Union, not `map(identity, ...)`: subjects can differ in callback type (some have
    # no dose events), and `map` widens to the typejoin `Individual{...} where CB`, which
    # dispatches dynamically. `Union{T} === T`, so homogeneous data is unaffected.
    individuals = isempty(individuals) ? individuals :
        convert(Vector{Union{unique(map(typeof, individuals))...}}, individuals)
    isempty(individuals) || _validate_recursion(model, get_const_cov(first(individuals)))
    pairing = re_correlation === nothing ? _build_pairing(individuals, model) :
        PairingInfo(ones(Int, length(individuals)), [collect(eachindex(individuals))])
    id_index = Dict{Any, Int}((keys_sorted[i] => i) for i in eachindex(keys_sorted))
    row_groups = RowGroups(groups, obs_groups)
    re_group_info = _build_re_group_info(model, df, individuals, row_groups, re_correlation)
    ind_weights = _build_individual_weights(df, weights_col, groups, keys_sorted, pairing, primary_id)
    lik_weights = lik_weights_col === nothing ? nothing :
        _LikWeights(
            lik_weights_col,
            _build_individual_weights(
                df, lik_weights_col, groups, keys_sorted, pairing, primary_id; batch_equal = false
            )
        )
    return DataModel(
        model, df, individuals, pairing, config, id_index, row_groups,
        re_group_info, ind_weights, lik_weights, Base.RefValue{Union{Nothing, ClosedFormPlan}}(nothing),
        Base.RefValue{Any}(missing), Base.RefValue{Any}(missing)
    )
end

function _build_individual_weights(
        df, col, groups, keys_sorted, pairing, primary_id; batch_equal::Bool = true
    )
    col === nothing && return nothing
    _require_col(df, col, batch_equal ? "weights" : "likelihood_weights")
    vals = _get_col(df, col)
    _check_missing(vals, col)
    eltype(vals) <: Real ||
        all(v -> v isa Real, vals) ||
        error("Weights column $(col) must be numeric.")
    _check_finite(vals, col)
    w = Vector{Float64}(undef, length(groups))
    for (i, rows) in enumerate(groups)
        wi = Float64(vals[rows[1]])
        all(r -> vals[r] == wi, rows) ||
            error("Weights column $(col) varies within $(primary_id) $(keys_sorted[i]); weights must be constant within each individual.")
        wi >= 0 ||
            error("Weights column $(col) has the negative weight $(wi) for $(primary_id) $(keys_sorted[i]); weights must be nonnegative.")
        w[i] = wi
    end
    any(>(0), w) || error("Weights column $(col) has no positive weight; at least one individual needs weight > 0.")
    batch_equal || return w
    # Individuals sharing a random-effect level form one marginal-likelihood term,
    # which can only carry one weight.
    for b in pairing.batches
        all(==(w[b[1]]), w[b]) && continue
        details = join(["$(keys_sorted[i]) => $(w[i])" for i in b], ", ")
        error("Weights column $(col) differs within a batch of individuals that share random-effect levels ($(primary_id): $(details)). Weights must be equal within each such batch.")
    end
    return w
end

"""
    get_model(dm::DataModel) -> Model

Return the [`Model`](@ref) stored in the `DataModel`.
"""
get_model(dm::DataModel) = dm.model

"""
    _dm_state_layout(dm::DataModel) -> Union{Nothing, NamedTuple}

Flat state layout of `dm`'s ODE (see `_de_state_layout`), probed with the first
individual's constant covariates.
"""
function _dm_state_layout(dm::DataModel)
    cached = dm.state_layout[]
    cached === missing || return cached
    model = dm.model
    layout = if model.de.de === nothing
        nothing
    else
        inds = get_individuals(dm)
        _de_state_layout(model, isempty(inds) ? NamedTuple() : get_const_cov(first(inds)))
    end
    dm.state_layout[] = layout
    return layout
end

# The layout when it has a vector state, `nothing` otherwise (all-scalar or unprobeable).
function _dm_state_layout_vec(dm::DataModel)
    layout = _dm_state_layout(dm)
    return (layout !== nothing && _de_layout_has_vector(layout)) ? layout : nothing
end

function _dm_has_vector_states(dm::DataModel)
    layout = _dm_state_layout(dm)
    return layout !== nothing && _de_layout_has_vector(layout)
end

"""
    get_closed_form_plan(dm::DataModel) -> ClosedFormPlan

Return the closed-form linear-ODE eligibility plan for `dm`, computing it lazily on
first call and caching it. Honors `get_solver_config(get_model(dm)).closed_form`
(`:off` disables detection; `:diagonal` errors when the system is not eligible).
See [`ClosedFormPlan`](@ref).
"""
function get_closed_form_plan(dm::DataModel)
    cached = dm.closed_form_plan[]
    cached === nothing || return cached
    model = dm.model
    mode = model.de.de === nothing ? :off : get_solver_config(model).closed_form
    plan = if mode === :off
        _NO_CLOSED_FORM
    else
        # Closed forms are scalar-per-state; a vector-valued state (layout probed from
        # @initialDE) always takes the numerical path.
        p = _dm_has_vector_states(dm) ? _NO_CLOSED_FORM : _detect_closed_form(model)
        if mode === :auto
            _cf_auto_eligible(p) ? p : _NO_CLOSED_FORM
        elseif mode === :all
            p            # opt-in: also general-linear and linear/nonlinear splits
        elseif mode === :diagonal
            (_cf_is_whole(p) && p.mode === :diagonal) ? p :
                !isempty(get_formulas_crossings(get_formulas(model))) ?
                error(
                    "closed_form=:diagonal is not available for models with crossing_time or " *
                    "crossing_rootval: crossings always use the numerical ODE path. Use " *
                    "closed_form=:auto or :off."
                ) :
                error(
                    "closed_form=:diagonal requires the whole ODE system to be diagonal, " *
                    "constant-coefficient linear with constant forcing, but this " *
                    "@DifferentialEquation is not. Use closed_form=:auto (also covers " *
                    "most linear systems of up to eight states), :all, or :off."
                )
        else
            error("closed_form must be :auto, :off, :all, or :diagonal; got $(repr(mode)).")
        end
    end
    dm.closed_form_plan[] = plan
    return plan
end

"""
    get_df(dm::DataModel) -> DataFrame

Return the original `DataFrame` used to construct the `DataModel`.
"""
get_df(dm::DataModel) = dm.df

"""
    get_individuals(dm::DataModel) -> Vector{Individual}

Return the vector of `Individual` structs (one per unique primary-id value).
"""
get_individuals(dm::DataModel) = dm.individuals

"""
    get_batches(dm::DataModel) -> Vector{Vector{Int}}

Return the list of batches, where each batch is a vector of individual indices.
Individuals in the same batch share at least one random-effect level and must be
estimated jointly.
"""
get_batches(dm::DataModel) = dm.pairing.batches

"""
    get_batch_ids(dm::DataModel) -> Vector{Int}

Return the batch index for each individual (length equals number of individuals).
"""
get_batch_ids(dm::DataModel) = dm.pairing.batch_ids

"""
    get_primary_id(dm::DataModel) -> Symbol

Return the primary individual-grouping column name.
"""
get_primary_id(dm::DataModel) = dm.config.primary_id

"""
    get_row_groups(dm::DataModel) -> RowGroups

Return the `RowGroups` struct mapping each individual index to its data-frame row
indices (all rows and observation-only rows).
"""
get_row_groups(dm::DataModel) = dm.row_groups

"""
    get_re_group_info(dm::DataModel) -> REGroupInfo

Return the `REGroupInfo` struct containing random-effect level values and per-row
level indices, plus per-individual row-level assignments.
"""
get_re_group_info(dm::DataModel) = dm.re_group_info

"""
    get_weights(dm::DataModel) -> Union{Nothing, Vector{Float64}}

Return the per-individual batch weights (in individual order), or `nothing` when
the `DataModel` was built without a `weights` column.
"""
get_weights(dm::DataModel) = dm.weights

# Weight of individual `i` / of a batch of individuals (batches carry one weight).
@inline _ind_weight(dm::DataModel, i::Integer) = dm.weights === nothing ? 1.0 : dm.weights[i]
@inline _batch_weight(dm::DataModel, inds) = dm.weights === nothing ? 1.0 : dm.weights[first(inds)]
# Single predicate for "this DataModel carries `weights` or `likelihood_weights`" (UQ guards, #437).
@inline _has_likelihood_weights(dm::DataModel) = !_no_weights(dm)

"""
    get_likelihood_weights(dm::DataModel) -> Union{Nothing, Vector{Float64}}

Return the per-individual conditional-likelihood weights (in individual order), or
`nothing` when the `DataModel` was built without a `likelihood_weights` column.
"""
get_likelihood_weights(dm::DataModel) = _lik_values(dm.likelihood_weights)

# Likelihood weights with their column name. Kept out of `DataModelConfig` so an unweighted
# DataModel has the same memory layout (and compiled code) as one built without the keyword.
struct _LikWeights
    col::Symbol
    v::Vector{Float64}
end
_lik_values(::Nothing) = nothing
_lik_values(w::_LikWeights) = w.v
_lik_weights_col(dm::DataModel) = _lik_col(dm.likelihood_weights)
_lik_col(::Nothing) = nothing
_lik_col(w::_LikWeights) = w.col

# Conditional log-likelihood ll of individual i raised to its likelihood weight. The
# `Nothing` method is the identity, so unweighted models compile to the unweighted code.
# Weight 0 gives 0 also for ll = -Inf (0 * -Inf is NaN).
@inline _lik_weight(::Nothing, i::Integer, ll) = ll
@inline _lik_weight(w::_LikWeights, i::Integer, ll) = iszero(w.v[i]) ? zero(ll) : w.v[i] * ll
# `get_weights(dm) === nothing` and no likelihood weights; by dispatch, so the unweighted
# method compiles to the plain `weights` check.
@inline _no_weights(dm::DataModel{M, D, I, P, C, K, G, R, Nothing}) where {M, D, I, P, C, K, G, R} =
    get_weights(dm) === nothing
@inline _no_weights(::DataModel) = false
# batch weight times likelihood weight of individual i (the batch weight alone when unweighted)
@inline _ind_wv(dm::DataModel{M, D, I, P, C, K, G, R, Nothing}, i::Integer) where {M, D, I, P, C, K, G, R} =
    _ind_weight(dm, i)
@inline _ind_wv(dm::DataModel, i::Integer) = _ind_weight(dm, i) * _ind_lik_weight(dm, i)
@inline _ind_lik_weight(dm::DataModel, i::Integer) =
    dm.likelihood_weights === nothing ? 1.0 : dm.likelihood_weights.v[i]

# The DataModel the random-effect samplers of SAEM/MCEM (and the posterior/predictive
# draws) evaluate: likelihood weights act on the M-step only, so the draws target the
# unweighted conditional posterior.
_sampling_dm(dm::DataModel{M, D, I, P, C, K, G, R, Nothing}) where {M, D, I, P, C, K, G, R} = dm
function _sampling_dm(dm::DataModel)
    return DataModel(
        getfield(dm, :payload), dm.df, dm.individuals, dm.id_index, dm.weights, nothing,
        dm.closed_form_plan, dm.state_layout, dm.ode_stiff
    )
end

"""
    get_time_col(dm::DataModel) -> Symbol

Return the time column name.
"""
@inline get_time_col(dm::DataModel) = dm.config.time_col

"""
    get_obs_cols(dm::DataModel) -> Vector{Symbol}

Return the observation (outcome) column names.
"""
@inline get_obs_cols(dm::DataModel) = dm.config.obs_cols

"""
    get_evid_col(dm::DataModel) -> Union{Nothing, Symbol}

Return the EVID column name (event handling), or `nothing` when events are disabled.
"""
@inline get_evid_col(dm::DataModel) = dm.config.evid_col

"""
    get_t0(dm::DataModel) -> Union{Nothing, Real}

Return the requested integration start time, or `nothing` when integration starts at
each individual's first data time. The actual start of an individual is
`min(t0, first row time)`.
"""
@inline get_t0(dm::DataModel) = dm.config.t0

# ── Individual accessors ─────────────────────────────────────────────────────

"""
    get_series(ind::Individual) -> IndividualSeries

Return the per-individual data series (observations, varying and dynamic covariates).
"""
@inline get_series(ind::Individual) = ind.series

"""
    get_const_cov(ind::Individual) -> NamedTuple

Return the individual's constant covariates.
"""
@inline get_const_cov(ind::Individual) = ind.const_cov

"""
    get_callbacks(ind::Individual)

Return the individual's event callbacks (`EventCallbacks`), or `nothing`.
"""
@inline get_callbacks(ind::Individual) = ind.callbacks

"""
    get_tspan(ind::Individual) -> Tuple

Return the individual's integration time span `(t_min, t_max)`.
"""
@inline get_tspan(ind::Individual) = ind.tspan

"""
    get_saveat(ind::Individual)

Return the individual's `saveat` grid, or `nothing` for dense saving.
"""
@inline get_saveat(ind::Individual) = ind.saveat

@inline get_tstops(ind::Individual) = ind.tstops
@inline _get_knots(ind::Individual) = ind.knots

# Default step budget of one ODE solve. A failing solve runs it out, so it is small; but the
# solver restarts at every event and covariate knot, so long dosing records need more.
_ode_maxiters(n_stops::Int) = 5000 + 500 * n_stops
_ode_maxiters(ind::Individual) = _ode_maxiters(length(get_tstops(ind)) + _n_events(get_callbacks(ind)))
_n_events(::Nothing) = 0
_n_events(e::EventCallbacks) = length(get_all_times(e))

# Per-individual random-effect grouping levels (distinct from
# `get_re_groups(re::RandomEffects)`, which maps RE names to grouping columns).
@inline get_re_groups(ind::Individual) = ind.re_groups

# ── IndividualSeries accessors ───────────────────────────────────────────────

"""
    get_obs(s::IndividualSeries) -> NamedTuple

Return the observation series.
"""
@inline get_obs(s::IndividualSeries) = s.obs

"""
    get_vary(s::IndividualSeries) -> NamedTuple

Return the time-varying covariate series.
"""
@inline get_vary(s::IndividualSeries) = s.vary

"""
    get_dyn(s::IndividualSeries) -> NamedTuple

Return the dynamic (interpolated) covariate series.
"""
@inline get_dyn(s::IndividualSeries) = s.dyn

# ── RowGroups / REGroupInfo / LaplaceRECache accessors (internal) ─────────────

@inline get_rows(rg::RowGroups) = rg.rows
@inline get_obs_rows(rg::RowGroups) = rg.obs_rows

# Primary-id value of individual `i`. Reads the individual's first *data* row, not its
# first observation row: an event-only subject (every row EVID != 0) has none.
@inline function _individual_id(dm, i::Integer)
    return get_df(dm)[get_rows(get_row_groups(dm))[i][1], get_primary_id(dm)]
end

@inline get_re_values(rgi::REGroupInfo) = rgi.values
@inline get_index_by_row(rgi::REGroupInfo) = rgi.index_by_row
@inline get_index_by_individual(rgi::REGroupInfo) = rgi.index_by_individual
@inline get_representative_row_by_level(rgi::REGroupInfo) = rgi.representative_row_by_level
@inline get_laplace_cache(rgi::REGroupInfo) = rgi.laplace_cache

# LaplaceRECache field accessors (hot path). `get_re_names`/`get_dims` are dispatched
# on the cache type here, distinct from their `RandomEffects` methods.
@inline get_re_names(c::LaplaceRECache) = c.re_names
@inline get_dims(c::LaplaceRECache) = c.dims
@inline get_is_scalar(c::LaplaceRECache) = c.is_scalar
@inline get_ind_level_ids(c::LaplaceRECache) = c.ind_level_ids
@inline get_re_index(c::LaplaceRECache) = c.re_index
@inline get_eta_template(c::LaplaceRECache) = c.eta_template
@inline get_row_template(c::LaplaceRECache) = c.row_template

function _find_individual_index(dm::DataModel, ind::Individual)
    for i in eachindex(dm.individuals)
        dm.individuals[i] === ind && return i
    end
    return nothing
end

"""
    get_re_indices(dm::DataModel, id_or_ind_or_idx; obs_only=true) -> NamedTuple

Return a `NamedTuple` mapping each random-effect name to a vector of level indices
for the specified individual.

The individual can be identified by its primary-id value, an `Individual` object,
or its integer position in `get_individuals(dm)`. An integer is looked up as a
primary-id value first, as in [`get_individual`](@ref), and only otherwise as a position.

# Keyword Arguments
- `obs_only::Bool = true`: if `true`, only return indices for observation rows;
  if `false`, include all rows (including event rows).
"""
function get_re_indices(dm::DataModel, ind::Individual; obs_only::Bool = true)
    idx = _find_individual_index(dm, ind)
    idx === nothing && error("Individual not found in DataModel.")
    return _re_indices_at(dm, idx; obs_only = obs_only)
end

function get_re_indices(dm::DataModel, id; obs_only::Bool = true)
    idx = get(dm.id_index, id, nothing)
    idx === nothing &&
        error("No individual found for id $(id). Check primary_id or data values.")
    return _re_indices_at(dm, idx; obs_only = obs_only)
end

function get_re_indices(dm::DataModel, idx::Int; obs_only::Bool = true)
    # An integer is a primary-id value first, as in `get_individual` (#488), then a position.
    pos = get(dm.id_index, idx, nothing)
    pos === nothing || return _re_indices_at(dm, pos; obs_only = obs_only)
    n = length(get_individuals(dm))
    1 <= idx <= n ||
        error("Individual index $(idx) is out of range: the DataModel has $(n) individual(s) (valid positions 1:$(n)), and $(idx) is not a $(get_primary_id(dm)) value either.")
    return _re_indices_at(dm, idx; obs_only = obs_only)
end

function _re_indices_at(dm::DataModel, idx::Int; obs_only::Bool = true)
    re_names = get_re_names(dm.model.random.random)
    info = dm.re_group_info.index_by_individual
    pairs = Pair{Symbol, Any}[]
    for re in re_names
        re_index = getfield(info, re)
        idxs = obs_only ? re_index.level_ids_obs[idx] : re_index.level_ids_all[idx]
        push!(pairs, re => idxs)
    end
    return NamedTuple(pairs)
end

"""
    get_individual(dm::DataModel, id) -> Individual

Return the `Individual` struct for the given primary-id value.
Raises an error if the id is not found.
"""
function get_individual(dm::DataModel, id)
    idx = get(dm.id_index, id, nothing)
    idx === nothing &&
        error("No individual found for id $(id). Check primary_id or data values.")
    return dm.individuals[idx]
end

"""
    get_covariates(dm::DataModel, covariate::Symbol) -> Vector

Return the per-individual values of a constant covariate, ordered by individual index.
Raises an error if the covariate is not present.
"""
function get_covariates(dm::DataModel, covariate::Symbol)
    isempty(dm.individuals) && return []
    first_cov = dm.individuals[1].const_cov
    hasproperty(first_cov, covariate) ||
        error("Covariate :$(covariate) not found. Available: $(propertynames(first_cov)).")
    return [getfield(ind.const_cov, covariate) for ind in dm.individuals]
end
