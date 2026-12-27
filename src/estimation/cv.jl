export cross_validate, fit_cv
export CVSpec, CVResult, CVFoldResult
export get_fold_results, get_obs_scores, get_spec
export get_mean_obs_loglikelihood, get_n_scored_obs

# ── Structs ───────────────────────────────────────────────────────────────────

"""
    CVSpec

Stores the fold split configuration for cross-validation. Row indices into the
original `DataModel`'s DataFrame are stored rather than full `DataModel` copies
to keep memory use low.

Created by [`cross_validate`](@ref).
"""
struct CVSpec{D <: DataModel}
    dm::D
    train_rows::Vector{Vector{Int}}
    test_rows::Vector{Vector{Int}}
    kind::Symbol
    n_folds::Int
end

"""
    CVFoldResult{R}

Results for a single cross-validation fold, including per-observation scores on
the held-out set and optionally the fitted `FitResult`. `converged` is the flag of the training
fit ([`get_converged`](@ref)), `missing` where the method has none.
"""
struct CVFoldResult{R}
    fold::Int
    test_loglikelihood::Float64
    obs_scores::DataFrame
    fit_result::R
    converged::Union{Bool, Missing}
end

"""
    CVResult

Aggregate cross-validation results. `obs_scores` combines all folds with a
`:fold` column. `mean_test_loglikelihood` and `std_test_loglikelihood` are the
mean and standard deviation of the per-fold *total* test log-likelihoods; they
weight every fold equally, which only compares folds fairly when the folds hold
equally many scored observations. `mean_obs_loglikelihood` is the aggregate test
log-likelihood divided by the total number of scored observations
(`n_scored_obs`) and is the fold-size-independent summary.
"""
struct CVResult
    spec::CVSpec
    fold_results::Vector{<:CVFoldResult}
    obs_scores::DataFrame
    mean_test_loglikelihood::Float64
    std_test_loglikelihood::Float64
    mean_obs_loglikelihood::Float64
    n_scored_obs::Int
end

# ── Accessors ─────────────────────────────────────────────────────────────────

"""
    get_fold_results(cv_res::CVResult) -> Vector{CVFoldResult}

Return the per-fold results stored in `cv_res`.
"""
get_fold_results(r::CVResult) = r.fold_results

"""
    get_obs_scores(cv_res::CVResult) -> DataFrame

Return the combined per-observation score table from all folds. Contains columns
`:fold`, `:individual`, `:time`, `:outcome`, `:obs`, `:loglikelihood`,
`:predicted_mean`, and optionally `:loss` when a loss function was supplied.
Under the Monte-Carlo random-effect modes `:loglikelihood` holds the individual's joint
predictive marginal on its first row and `0.0` on the others (see [`fit_cv`](@ref)).
"""
get_obs_scores(r::CVResult) = r.obs_scores

"""
    get_spec(cv_res::CVResult) -> CVSpec

Return the [`CVSpec`](@ref) that describes the fold split used to produce `cv_res`.
"""
get_spec(r::CVResult) = r.spec

"""
    get_mean_obs_loglikelihood(cv_res::CVResult) -> Float64

Return the aggregate test log-likelihood divided by the number of scored held-out
observations. Unlike `mean_test_loglikelihood` (a plain mean of per-fold totals) this
does not depend on how the observations are distributed over folds.
"""
get_mean_obs_loglikelihood(r::CVResult) = r.mean_obs_loglikelihood

"""
    get_n_scored_obs(cv_res::CVResult) -> Int

Return the number of held-out observations that were scored across all folds: every
score that is not `NaN`, so a score of `-Inf` counts.
"""
get_n_scored_obs(r::CVResult) = r.n_scored_obs

# ── Internal helpers ──────────────────────────────────────────────────────────

_rebuild_dm(dm_ref::DataModel, rows::Vector{Int}) = _rebuild_dm(dm_ref, get_df(dm_ref)[rows, :])

function _rebuild_dm(dm_ref::DataModel, df_sub::AbstractDataFrame)
    cfg = dm_ref.config
    return DataModel(
        get_model(dm_ref), df_sub;
        primary_id = cfg.primary_id, time_col = cfg.time_col,
        evid_col = cfg.evid_col, amt_col = cfg.amt_col,
        rate_col = cfg.rate_col, cmt_col = cfg.cmt_col, t0 = cfg.t0,
        ss_col = cfg.ss_col, ii_col = cfg.ii_col, addl_col = cfg.addl_col,
        serialization = cfg.serialization, weights = cfg.weights_col,
        likelihood_weights = _lik_weights_col(dm_ref)
    )
end

# Some observation folds keep the held-out rows with their outcomes missing, because deleting
# a row changes more than the outcomes: a sequential (HMM or Markov) filter joins the remaining
# rows, a dynamic covariate loses a knot, a differential equation can start or end at another
# time, and a constant covariate can lose the only row that records it.
function _cv_train_dm(cv_spec::CVSpec, f::Int, eval_rows::Vector{Int})
    dm_ref = cv_spec.dm
    held = _cv_masked_rows(cv_spec, f, eval_rows)
    held === nothing && return _rebuild_dm(dm_ref, cv_spec.train_rows[f])
    df = get_df(dm_ref)[_cv_trained_rows(cv_spec, f, eval_rows), :]
    for col in get_obs_cols(dm_ref)
        _is_covariate_column(get_model(dm_ref), col) &&
            error("fit_cv: the training data of this model must keep the held-out rows with missing outcomes, but the outcome column $(col) is also read as a covariate. Give the covariate a copy of the column under another name, or use kind = :id.")
        allowmissing!(df, col)
        df[held, col] .= missing
    end
    return _rebuild_dm(dm_ref, df)
end

# Which of the rows `_cv_train_dm` keeps have masked outcomes; `nothing` on the rows-only route.
function _cv_masked_rows(cv_spec::CVSpec, f::Int, eval_rows::Vector{Int})
    cv_spec.kind == :observation && _cv_needs_held_rows(cv_spec.dm) || return nothing
    train_set = Set(cv_spec.train_rows[f])
    return BitVector(r ∉ train_set for r in _cv_trained_rows(cv_spec, f, eval_rows))
end

# An individual without a training row stays out, as on the rows-only route.
function _cv_trained_rows(cv_spec::CVSpec, f::Int, eval_rows::Vector{Int})
    ids = _get_col(get_df(cv_spec.dm), get_primary_id(cv_spec.dm))
    trained = Set(ids[r] for r in cv_spec.train_rows[f])
    return filter(r -> ids[r] in trained, eval_rows)
end

function _cv_needs_held_rows(dm::DataModel)
    model, df = get_model(dm), get_df(dm)
    cov = get_covariates(model)
    markov = _cv_has_markov_outcome(dm)
    (markov === true || !isempty(cov.dynamic)) && return true
    if any(c -> _is_covariate_column(model, c), get_obs_cols(dm))
        # The covariate would be missing with the masked outcome, so these rows are deleted. Only an
        # observation at which the integration starts cannot be: it is before `t0` and all event rows.
        get_de(model) === nothing && return markov === missing   # perhaps a chain: `_cv_train_dm` stops
        t, rg = _get_col(df, get_time_col(dm)), get_row_groups(dm)
        return any(zip(get_rows(rg), get_obs_rows(rg))) do (rows, obs)
            minimum(t[obs]; init = Inf) < minimum(t[setdiff(rows, obs)]; init = something(get_t0(dm), Inf))
        end
    end
    return markov === missing || get_de(model) !== nothing ||
        any(n -> any(c -> any(ismissing, _get_col(df, c)), _const_cov_columns(cov, n)), cov.constants)
end

# Has the model a hidden Markov or observed-state Markov outcome? By name, and by the type of the
# distribution, which also finds one built in a helper. `missing` where the formulas cannot be evaluated:
# they need the ODE solution, or reject the declared start values.
function _cv_has_markov_outcome(dm::DataModel)
    model, cfg = get_model(dm), dm.config
    any(
        n -> _saem_is_hmm_call_name(n) || _is_observed_markov_call_name(n),
        get_formulas_ir(get_formulas(model)).call_heads
    ) && return true
    return try
        obs = _probe_first_observation_distributions(
            model, get_df(dm); primary_id = cfg.primary_id, time_col = cfg.time_col, evid_col = cfg.evid_col
        )
        any(_is_hmm_dist, values(obs))
    catch err
        err isa InterruptException && rethrow()
        missing
    end
end

# A DataModel needs one individual with positive weight of each kind; fold rows that
# lack one cannot be rebuilt.
function _cv_rows_unweighted(dm::DataModel, rows::Vector{Int})
    get_weights(dm) === nothing && get_likelihood_weights(dm) === nothing && return false
    inds = unique(dm.id_index[id] for id in _get_col(get_df(dm), get_primary_id(dm))[rows])
    return all(i -> _ind_weight(dm, i) == 0, inds) || all(i -> _ind_lik_weight(dm, i) == 0, inds)
end

# Pinned levels a fold's training rows lack have nothing to pin there (expects
# `constants_re` already normalized against the full data).
function _cv_fold_constants_re(dm_train::DataModel, constants_re::NamedTuple)
    isempty(constants_re) && return constants_re
    vals = get_re_group_info(dm_train).values
    return NamedTuple(
        (
            re => Dict{Any, Any}(k => v for (k, v) in spec if k in getfield(vals, re))
                for (re, spec) in Base.pairs(constants_re)
        )
    )
end

function _cv_has_re_support(res::FitResult)
    r = get_result(res)
    return r isa FrequentistREResult || r isa GHQuadratureResult ||
        r isa MCEMResult || r isa SAEMResult
end

# ── cross_validate ────────────────────────────────────────────────────────────

"""
    cross_validate(dm::DataModel, n_folds::Int; kind=:id, rng=Xoshiro(42))

Partition `dm` into `n_folds` train/test splits for cross-validation.

- `kind=:id` — whole individuals are assigned to folds; test individuals are
  entirely absent from training.
- `kind=:observation` — observations from each individual are distributed
  across folds (floor/ceiling split); training includes all event rows for
  individuals with any training observations. Where deleting a row would change more than
  its outcomes (differential equation, dynamic covariate, hidden or observed-state Markov
  outcome, constant covariate with missing cells), the training data keep the held-out rows
  with missing outcomes. An outcome column that is also read as a covariate cannot be masked:
  `fit_cv` deletes its rows, or stops with an error where that would change the model.

Returns a [`CVSpec`](@ref) storing row indices only (not full `DataModel`s).
"""
function cross_validate(
        dm::DataModel, n_folds::Int;
        kind::Union{Symbol, AbstractString} = :id,
        rng::AbstractRNG = _default_rng()
    )
    _check_re_correlation(dm, "cross_validate")
    kind = _as_symbol(kind)
    n_folds >= 2 || error("n_folds must be ≥ 2, got $n_folds")
    kind ∈ (:id, :observation) || error("kind must be :id or :observation, got $kind")
    # With `t0 = nothing` each DataModel resolves an individual's integration start from
    # the rows it holds. An observation split can drop that individual's earliest row from
    # the training fold but not from the scoring fold, so the initial condition would fire
    # at different times in the fitted and the scored model (#304).
    if kind == :observation && get_t0(dm) === nothing && get_de(get_model(dm)) !== nothing
        error("cross_validate(kind = :observation) needs an explicit t0 on a model with a differential equation: with t0 = nothing each fold re-derives every individual's integration start from the rows it keeps, so the training and the scoring model would apply the initial conditions at different times. Rebuild the DataModel with t0 = <first observation time> (e.g. t0 = 0.0), or use kind = :id.")
    end
    n = length(get_individuals(dm))
    if kind == :id
        n >= n_folds || error("n_folds ($n_folds) exceeds number of individuals ($n)")
    else
        # Observation folds split each individual's observations round-robin, so the
        # binding constraint is observations per individual, not the individual count
        # (#229): every fold needs at least one observation to score.
        max_obs = maximum(length.(get_obs_rows(get_row_groups(dm))); init = 0)
        max_obs >= n_folds ||
            error("n_folds ($n_folds) exceeds the largest number of observations for one individual ($max_obs); some folds would be empty.")
    end

    train_rows = Vector{Vector{Int}}(undef, n_folds)
    test_rows = Vector{Vector{Int}}(undef, n_folds)

    if kind == :id
        perm = shuffle(rng, 1:n)
        fold_of = Vector{Int}(undef, n)
        for k in 1:n
            fold_of[perm[k]] = ((k - 1) % n_folds) + 1
        end
        for f in 1:n_folds
            test_inds = findall(==(f), fold_of)
            train_inds = findall(!=(f), fold_of)
            test_rows[f] = sort(
                vcat(
                    (
                        get_rows(get_row_groups(dm))[i]
                            for i in test_inds
                    )...
                )
            )
            train_rows[f] = sort(
                vcat(
                    (
                        get_rows(get_row_groups(dm))[i]
                            for i in train_inds
                    )...
                )
            )
        end
    else  # :observation
        test_sets = [Int[] for _ in 1:n_folds]
        train_sets = [Int[] for _ in 1:n_folds]
        for i in 1:n
            all_i = get_rows(get_row_groups(dm))[i]
            obs_i = get_obs_rows(get_row_groups(dm))[i]
            event_i = setdiff(all_i, obs_i)
            perm = shuffle(rng, 1:length(obs_i))
            obs_shuffled = obs_i[perm]
            fold_obs = [Int[] for _ in 1:n_folds]
            for (k, row) in enumerate(obs_shuffled)
                push!(fold_obs[((k - 1) % n_folds) + 1], row)
            end
            for f in 1:n_folds
                test_f = fold_obs[f]
                train_f = vcat((fold_obs[g] for g in 1:n_folds if g != f)...)
                if !isempty(test_f)
                    append!(test_sets[f], event_i)
                    append!(test_sets[f], test_f)
                end
                if !isempty(train_f)
                    append!(train_sets[f], event_i)
                    append!(train_sets[f], train_f)
                end
            end
        end
        for f in 1:n_folds
            test_rows[f] = sort(unique(test_sets[f]))
            train_rows[f] = sort(unique(train_sets[f]))
        end
    end

    return CVSpec(dm, train_rows, test_rows, kind, n_folds)
end

# ── Per-observation evaluation ────────────────────────────────────────────────

# Mirrors _loglikelihood_individual but collects per-obs rows instead of
# accumulating. HMM filter state (hmm_priors) is maintained sequentially.
# Returns empty DataFrame on ODE failure; records NaN for non-finite logpdf.
# A numeric error of the model (preDE, DE right-hand side, formulas) is scored like a
# failed solve, as `_loglikelihood_individual` scores it -Inf.
function _eval_individual_obs(
        dm::DataModel, idx::Int, θ, η_ind, cache::_LLCache,
        loss::Union{Nothing, Function};
        score_rows::Union{Nothing, BitVector} = nothing,
        score_failed::Bool = false
    )
    try
        return __eval_individual_obs(dm, idx, θ, η_ind, cache, loss; score_rows, score_failed)
    catch err
        _is_numeric_error(err) || rethrow(err)
        return score_failed ? _cv_failed_obs(dm, idx, loss, score_rows) : DataFrame()
    end
end

function __eval_individual_obs(
        dm::DataModel, idx::Int, θ, η_ind, cache::_LLCache,
        loss::Union{Nothing, Function};
        score_rows::Union{Nothing, BitVector} = nothing,
        score_failed::Bool = false
    )
    model = get_model(dm)
    ind = get_individuals(dm)[idx]
    obs_rows = get_obs_rows(get_row_groups(dm))[idx]
    isempty(obs_rows) && return DataFrame()
    const_cov = get_const_cov(ind)
    obs_series = get_obs(get_series(ind))
    vary_cache = cache.vary_cache === nothing ? nothing : cache.vary_cache[idx]
    η_ind isa NamedTuple && (η_ind = ComponentArray(η_ind))

    # ODE solving — shared scaffolding with _loglikelihood_individual (the preDE
    # NamedTuple is computed once and reused for the compile context and u0).
    sol_accessors = nothing
    if get_de(model) !== nothing
        pre = calculate_prede(model, θ, η_ind, const_cov)
        sol_accessors = _ll_solve_de(dm, idx, θ, η_ind, cache, pre)
        if sol_accessors === nothing
            return score_failed ? _cv_failed_obs(dm, idx, loss, score_rows) : DataFrame()
        end
    end

    obs_cols = get_obs_cols(dm)
    rowwise_re = _needs_rowwise_random_effects(dm, idx; obs_only = true)
    T_el = promote_type(eltype(θ), eltype(η_ind))
    T_hmm = T_el
    hmm_priors = nothing
    hmm_seen = nothing
    hmm_init = nothing
    time_vec = _get_col(get_df(dm), get_time_col(dm))[obs_rows]
    id_val = get_df(dm)[get_rows(get_row_groups(dm))[idx][1], get_primary_id(dm)]

    rows_out = NamedTuple[]

    for i in eachindex(obs_rows)
        # Rows outside the scored set are still evaluated (the HMM filter has to run
        # through them) but are not reported.
        keep_row = score_rows === nothing || score_rows[obs_rows[i]]
        vary = vary_cache === nothing ? _varying_at(dm, ind, i, time_vec) : vary_cache[i]
        η_row = _row_random_effects_at(dm, idx, i, η_ind, rowwise_re; obs_only = true)
        obs = sol_accessors === nothing ?
            calculate_formulas_obs(model, θ, η_row, const_cov, vary) :
            calculate_formulas_obs(model, θ, η_row, const_cov, vary, sol_accessors)
        t_i = Float64(time_vec[i])

        for (j, col) in pairs(obs_cols)
            y_raw = getfield(obs_series, col)[i]
            dist = getproperty(obs, col)

            is_hmm = _is_hmm_dist(dist)

            if is_hmm
                # HMM filter state must be maintained across obs — mirrors
                # _loglikelihood_individual exactly, but records lp instead of accumulating.
                if hmm_seen === nothing
                    hmm_init = Vector{Vector{T_hmm}}(undef, length(obs_cols))
                    hmm_seen = falses(length(obs_cols))
                end
                hs = hmm_seen::BitVector
                hi = hmm_init::Vector{Vector{T_hmm}}
                if !hs[j]
                    init_probs = dist isa CoarsedObservedStatesMarkovModel ?
                        dist.base_dist.initial_dist.p : dist.initial_dist.p
                    buf = Vector{T_hmm}(undef, length(init_probs))
                    copyto!(buf, init_probs)
                    hi[j] = buf
                    hs[j] = true
                end
                init_p = hi[j]
                dist_up = _hmm_pin_initial_probs(dist, init_p)
                hmm_priors === nothing && (hmm_priors = Dict{Symbol, Any}())
                prior = get(hmm_priors::Dict{Symbol, Any}, col, nothing)
                dist_use = try
                    _hmm_with_prior(dist_up, prior)
                catch e
                    (e isa DomainError || e isa ArgumentError) ? dist_up : rethrow(e)
                end
                if y_raw === missing
                    (hmm_priors::Dict{Symbol, Any})[col] = try
                        probabilities_hidden_states(dist_use)
                    catch
                        prior
                    end
                    continue
                end
                lp = try
                    Float64(logpdf(dist_use, y_raw))
                catch e
                    (e isa DomainError || e isa ArgumentError) ? NaN : rethrow(e)
                end
                pm = try
                    Float64(mean(dist_use))
                catch
                    NaN
                end
                (hmm_priors::Dict{Symbol, Any})[col] = try
                    posterior_hidden_states(dist_use, y_raw)
                catch
                    prior
                end
                row = if loss !== nothing
                    lv = try
                        loss(dist_use, y_raw)
                    catch
                        NaN
                    end
                    (
                        individual = id_val, time = t_i, outcome = col,
                        obs = _cv_obs_float(y_raw), loglikelihood = lp, predicted_mean = pm, loss = lv,
                    )
                else
                    (
                        individual = id_val, time = t_i, outcome = col,
                        obs = _cv_obs_float(y_raw), loglikelihood = lp, predicted_mean = pm,
                    )
                end
                keep_row && push!(rows_out, row)
            else
                _obs_is_missing(y_raw) && continue
                # `-Inf` is a valid score (the model rules the held-out value out); only
                # a failed evaluation may become `NaN`, which aggregation drops (#249).
                yv = _obs_shape(dist, _narrow_if_observed(y_raw))
                lp = try
                    v = y_raw isa _MaskedCell ? _masked_logpdf(dist, y_raw, col, i) : _fast_logpdf(dist, yv)
                    v === nothing && (v = logpdf(dist, yv))
                    Float64(v)
                catch e
                    (e isa DomainError || e isa ArgumentError) ? NaN : rethrow(e)
                end
                pm = try
                    Float64(mean(dist))
                catch
                    NaN
                end
                row = if loss !== nothing
                    lv = try
                        loss(dist, y_raw)
                    catch
                        NaN
                    end
                    (
                        individual = id_val, time = t_i, outcome = col,
                        obs = _cv_obs_float(y_raw), loglikelihood = lp, predicted_mean = pm, loss = lv,
                    )
                else
                    (
                        individual = id_val, time = t_i, outcome = col,
                        obs = _cv_obs_float(y_raw), loglikelihood = lp, predicted_mean = pm,
                    )
                end
                keep_row && push!(rows_out, row)
            end
        end
    end

    return isempty(rows_out) ? DataFrame() : DataFrame(rows_out)
end

# A failed ODE solve rules the individual's data out, as in `loglikelihood`: every
# scored observation gets -Inf instead of silently leaving the fold.
function _cv_failed_obs(dm::DataModel, idx::Int, loss, score_rows)
    obs_rows = get_obs_rows(get_row_groups(dm))[idx]
    obs_series = get_obs(get_series(get_individuals(dm)[idx]))
    time_vec = _get_col(get_df(dm), get_time_col(dm))[obs_rows]
    id_val = get_df(dm)[get_rows(get_row_groups(dm))[idx][1], get_primary_id(dm)]
    rows_out = NamedTuple[]
    for i in eachindex(obs_rows)
        (score_rows === nothing || score_rows[obs_rows[i]]) || continue
        for col in get_obs_cols(dm)
            y = getfield(obs_series, col)[i]
            _obs_is_missing(y) && continue
            row = (
                individual = id_val, time = Float64(time_vec[i]), outcome = col,
                obs = _cv_obs_float(y), loglikelihood = -Inf, predicted_mean = NaN,
            )
            push!(rows_out, loss === nothing ? row : merge(row, (loss = NaN,)))
        end
    end
    return isempty(rows_out) ? DataFrame() : DataFrame(rows_out)
end

# ── Fold-level evaluation helpers ─────────────────────────────────────────────

function _cv_collect_obs(dm_test, θu, η_vec, ll_cache_test, loss, score_rows = nothing)
    dfs = DataFrame[]
    empty_eta = ComponentArray()
    for j in 1:length(get_individuals(dm_test))
        η_j = η_vec === nothing ? empty_eta : η_vec[j]
        df = _eval_individual_obs(
            dm_test, j, θu, η_j, ll_cache_test, loss; score_rows = score_rows,
            score_failed = true
        )
        isempty(df) || push!(dfs, df)
    end
    return isempty(dfs) ? DataFrame() : vcat(dfs...)
end

# Vector-valued observations (multivariate outcomes) have no scalar `obs` column
# entry; the loglikelihood/loss columns still carry their information.
_cv_obs_float(y) = y isa Number ? Float64(y) : NaN

# RE value of an unseen level, shaped like `ref` (a scalar or vector component of a
# reference η): the population value of `predict(re_mode = :population)` (#603).
const _CV_NO_MEAN = ("fit_cv(unseen_re_mode = :mean)", "`unseen_re_mode = :montecarlo`")
function _cv_prior_mean(re::Symbol, dist, ref)
    v = _re_population_mean(re, dist, length(ref))
    ref isa AbstractVector || return Float64(first(v))
    return v isa AbstractVector ? collect(Float64, v) : fill(Float64(v), length(ref))
end

# An individual with several levels of a random effect carries one value per level.
_cv_per_level(v, n::Int) = n == 1 ? v : [copy(v) for _ in 1:n]
_cv_first_level(v, n::Int) = n == 1 ? v : first(v)

# Single-level reference shape of each RE, from training individual 1.
function _cv_level_ref(dm_train, η1, re_names)
    g = get_re_groups(get_individuals(dm_train)[1])
    return NamedTuple(
        (re => _cv_first_level(getproperty(η1, re), length(getproperty(g, re))) for re in re_names)
    )
end

# Build a prior-mean η ComponentArray for unseen test individual `j`, evaluating
# each RE distribution at that individual's constant covariates. `ref_eta` holds
# one level's shape per RE; the result has one value per level of individual `j`.
function _cv_prior_mean_eta(
        dm, j, θu, dists_builder, model_funs, helpers, re_names, ref_eta
    )
    ind = get_individuals(dm)[j]
    dists = dists_builder(θu, get_const_cov(ind), model_funs, helpers)
    g = get_re_groups(ind)
    nt = NamedTuple(
        (
            re => _cv_per_level(
                    _cv_prior_mean(re, getproperty(dists, re), getproperty(ref_eta, re)),
                    length(getproperty(g, re))
                )
                for re in re_names
        )
    )
    return ComponentArray(nt)
end

_cv_levels(g, re) = (l = getproperty(g, re); l isa AbstractVector ? l : [l])

# Value of level position `k` of `re` in an individual's η.
_cv_level_value(η, re, nlev::Int, k::Int) =
    nlev == 1 ? getproperty(η, re) : getproperty(η, re)[k]

# (re, level) => (training individual, level position, its level count). A test
# individual's level vector can be any subset or permutation of the trained levels, so
# levels are resolved one at a time, not by the individual's whole level vector.
# `held` marks rows `_cv_train_dm` masked: a level only they carry has no training data
# and counts as unseen, as it would had the rows been dropped.
function _cv_trained_levels(dm_train, re_names, held = nothing)
    out = Dict{Tuple{Symbol, Any}, Tuple{Int, Int, Int}}()
    model = get_model(dm_train)
    re_cols = get_re_groups(get_random(model))
    df = get_df(dm_train)
    rg = get_row_groups(dm_train)
    for (i, ind) in enumerate(get_individuals(dm_train))
        g = get_re_groups(ind)
        lrows = held === nothing ? Int[] :
            filter(r -> !held[r], _re_rows(model, get_rows(rg)[i], get_obs_rows(rg)[i]))
        for re in re_names
            lv = _cv_levels(g, re)
            kept = held === nothing ? nothing : Set(_get_col(df, getfield(re_cols, re))[lrows])
            for (k, lvl) in enumerate(lv)
                (kept === nothing || lvl in kept) && (out[(re, lvl)] = (i, k, length(lv)))
            end
        end
    end
    return out
end

_cv_float(v) = v isa AbstractArray ? Vector{Float64}(vec(v)) : Float64(v)

# η of test individual `ind`: a level pinned in `fixed_maps` (constants_re, normalized on
# the full data) takes its pinned value, every other level `value(re, level)`.
function _cv_test_eta(ind, re_names, fixed_maps::NamedTuple, value)
    g = get_re_groups(ind)
    return ComponentArray(
        NamedTuple(
            map(re_names) do re
                fixed = haskey(fixed_maps, re) ? getfield(fixed_maps, re) : nothing
                lv = _cv_levels(g, re)
                vals = [
                    _cv_float(fixed !== nothing && haskey(fixed, lvl) ? fixed[lvl] : value(re, lvl))
                        for lvl in lv
                ]
                return re => (length(lv) == 1 ? vals[1] : vals)
            end
        )
    )
end

# Prior-mean η of every individual of `dm`, for fits without empirical-Bayes modes.
function _cv_population_eta(dm, θu, re_names, fixed_maps::NamedTuple)
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = get_model_funs(get_model(dm))
    helpers = get_helper_funs(get_model(dm))
    return map(get_individuals(dm)) do ind
        dists = dists_builder(θu, get_const_cov(ind), model_funs, helpers)
        _cv_test_eta(
            ind, re_names, fixed_maps, (re, lvl) -> begin
                d = getproperty(dists, re)
                _cv_prior_mean(re, d, d isa UnivariateDistribution ? 0.0 : zeros(length(d)))
            end
        )
    end
end

# Pooled path: every test individual — seen or unseen — gets the deterministic
# plug-in η evaluated from their own covariates with the strategies resolved by
# the training fit (replays demotions and fixed Monte-Carlo draws exactly).
function _cv_evaluate_pooled(dm_test, res_train, θu, ll_cache_test, loss, score_rows)
    η_test = _compute_pooled_etas(dm_test, θu, get_result(res_train).strategies)
    return _cv_collect_obs(dm_test, θu, η_test, ll_cache_test, loss, score_rows)
end

# EBE path: pre-build η for each test individual (seen → training EBE,
# unseen → RE prior mean).
function _cv_evaluate_ebe(
        dm_train, dm_test, res_train, θu, ll_cache_test, loss,
        constants_re, score_rows, fixed_maps, held
    )
    bstars, batch_infos, _, const_cache, _, _ = _resolve_bstars_for_re(
        dm_train, res_train, constants_re
    )
    η_train_vec = _eta_from_eb(dm_train, batch_infos, bstars, const_cache, θu)
    dists_builder = create_random_effect_distribution(get_random(get_model(dm_test)))
    model_funs_test = get_model_funs(get_model(dm_test))
    helpers_test = get_helper_funs(get_model(dm_test))
    re_names = get_re_names(get_random(get_model(dm_test)))
    ref_eta = _cv_level_ref(dm_train, η_train_vec[1], re_names)
    # Levels are resolved one random effect and one level at a time: in a crossed design
    # a test individual can share a trained level for one effect (say SITE) while its
    # level for another (say ID) is new, and only the genuinely new one needs the prior
    # (#226).
    level_train = _cv_trained_levels(dm_train, re_names, held)
    η_test = map(1:length(get_individuals(dm_test))) do j
        ind = get_individuals(dm_test)[j]
        prior = nothing
        _cv_test_eta(
            ind, re_names, fixed_maps, (re, lvl) -> begin
                t = get(level_train, (re, lvl), nothing)
                t === nothing || return _cv_level_value(η_train_vec[t[1]], re, t[3], t[2])
                prior === nothing && (
                    prior = _cv_prior_mean_eta(
                        dm_test, j, θu, dists_builder,
                        model_funs_test, helpers_test, re_names, ref_eta
                    )
                )
                _check_class_mean(
                    re, getproperty(dists_builder(θu, get_const_cov(ind), model_funs_test, helpers_test), re), _CV_NO_MEAN...
                )
                return _cv_first_level(getproperty(prior, re), length(_cv_levels(get_re_groups(ind), re)))
            end
        )
    end
    return _cv_collect_obs(dm_test, θu, η_test, ll_cache_test, loss, score_rows)
end

# Marginal log-likelihood of the test persons in `new`, given the values of the levels in `pins`, by importance sampling
# (`_marginal_is`, standard error about 0.05 per person). Draws from the random-effect distribution alone miss the
# narrow posterior of a person with many observations: 100 of them were up to 22 log units too low.
# shortcut: a person that shares a new level with another one keeps the draws of `_cv_evaluate_mc`
function _cv_new_person_lls(dm_test, θu, pins, new, ll_cache_test)
    out = Dict{Int, Float64}()
    isempty(new) && return out
    dm = _sampling_dm(dm_test)
    constants_re = _normalize_constants_re(dm, pins; strict = false)
    _, infos, _ = _build_re_batch_infos(dm, constants_re)
    ks = [k for (k, info) in enumerate(infos) if length(get_inds(info)) == 1 && first(get_inds(info)) in new]
    isempty(ks) && return out
    cache = build_ll_cache(
        dm; ode_args = get_ode_args(ll_cache_test), ode_kwargs = get_ode_kwargs(ll_cache_test), force_saveat = true
    )
    c = _marginal_refine!(_marginal_is(dm, θu; constants_re, ll_cache = cache, weighted = false), 0.05; batches = ks)
    for k in ks
        out[first(get_inds(infos[k]))] = c.batches[k].val
    end
    return out
end

# MC path: marginalize over the conditional (seen) or prior (unseen) using S MC draws.
# The score is the per-individual JOINT marginal log(1/S Σ_s Π_r p(y_r|η_s)) (#290): the
# row log-likelihoods are summed within an individual per draw, then logsumexp'd across
# draws. It is carried on the individual's first row with 0.0 on the others, so every
# consumer that sums `:loglikelihood` stays correct; per-row values are therefore not
# per-observation densities in these modes. Predicted means/losses stay per-row means.
function _cv_evaluate_mc(
        dm_train, dm_test, res_train, θu, ll_cache_test, loss,
        seen_re_mode, unseen_re_mode, n_mc_samples, rng, re_names,
        constants_re, score_rows, fixed_maps, held
    )
    bstars, batch_infos, _, const_cache, ll_cache_train, _ = _resolve_bstars_for_re(
        dm_train, res_train, constants_re
    )
    η_train_vec = _eta_from_eb(dm_train, batch_infos, bstars, const_cache, θu)

    # Lookup per random effect and level, not per full level tuple: a crossed test
    # individual can share one trained level while another of its levels is new, and only
    # the new one needs the prior (#229).
    level_train = _cv_trained_levels(dm_train, re_names, held)
    batch_of = Dict{Int, Int}(i => bi for (bi, info) in enumerate(batch_infos) for i in get_inds(info))
    ref_eta = _cv_level_ref(dm_train, η_train_vec[1], re_names)

    # Conditional samples for seen individuals (Laplace or MCMC path)
    bstars_per_sample = seen_re_mode == :conditional ?
        _sample_conditional_bstars(
            dm_train, batch_infos, bstars, θu,
            const_cache, ll_cache_train, res_train, n_mc_samples, rng;
            constants_re = _res_constants_re(res_train, constants_re)
        ) : nothing

    # RE distribution builder — used for unseen :montecarlo draws and :mean plug-in.
    dists_builder = create_random_effect_distribution(get_random(get_model(dm_test)))
    model_funs_test = get_model_funs(get_model(dm_test))
    helpers_test = get_helper_funs(get_model(dm_test))

    n_test = length(get_individuals(dm_test))
    sample_rngs = _spawn_child_rngs(rng, n_mc_samples)

    # Prior-mean η for unseen individuals under :mean — identical across samples.
    mean_eta_cache = Dict{Int, ComponentArray}()
    # Unseen-individual RE distributions are θ-fixed — build once per individual
    # instead of once per (sample, individual). The rand stream is unchanged.
    unseen_dists_cache = Dict{Int, Any}()

    # Collect per-sample DataFrames: all_dfs[s] = vector of DataFrames, one per test individual
    all_dfs = [Vector{DataFrame}(undef, n_test) for _ in 1:n_mc_samples]
    for s in 1:n_mc_samples
        srng = sample_rngs[s]
        # Conditional draws are built per training individual, once per sample.
        cond_cache = Dict{Int, ComponentArray}()
        for j in 1:n_test
            ind_j = get_individuals(dm_test)[j]
            g = get_re_groups(ind_j)
            unseen_dists() = get!(
                () -> dists_builder(
                    θu, get_const_cov(ind_j), model_funs_test, helpers_test
                ),
                unseen_dists_cache, j
            )
            prior_eta() = get!(
                () -> _cv_prior_mean_eta(
                    dm_test, j, θu, dists_builder,
                    model_funs_test, helpers_test,
                    re_names, ref_eta
                ),
                mean_eta_cache, j
            )
            η_j = _cv_test_eta(
                ind_j, re_names, fixed_maps, (re, lvl) -> begin
                    tinfo = get(level_train, (re, lvl), nothing)
                    return if tinfo !== nothing && seen_re_mode == :conditional
                        ti, k, nlev = tinfo
                        bi = batch_of[ti]
                        η_ti = get!(cond_cache, ti) do
                            ComponentArray(
                                _build_eta_ind(
                                    dm_train, ti, batch_infos[bi],
                                    bstars_per_sample[s][bi], const_cache, θu
                                )
                            )
                        end
                        _cv_level_value(η_ti, re, nlev, k)
                    elseif tinfo !== nothing   # :ebe — same for every sample
                        _cv_level_value(η_train_vec[tinfo[1]], re, tinfo[3], tinfo[2])
                    elseif unseen_re_mode == :montecarlo
                        rand(srng, getproperty(unseen_dists(), re))
                    else                       # :mean — same for every sample
                        _check_class_mean(re, getproperty(unseen_dists(), re), _CV_NO_MEAN...)
                        _cv_first_level(getproperty(prior_eta(), re), length(_cv_levels(g, re)))
                    end
                end
            )

            all_dfs[s][j] = _eval_individual_obs(
                dm_test, j, θu, η_j, ll_cache_test, loss; score_rows = score_rows
            )
        end
    end

    # A test person with a new level is scored by its marginal log-likelihood, given its fixed levels and the training
    # modes of its trained ones. Draws of a trained level, partly scored persons and simplex-valued effects keep the draws.
    obs_rows_test = get_obs_rows(get_row_groups(dm_test))
    pins = NamedTuple(re => Dict{Any, Any}() for re in re_names)
    fresh, drawn = falses(n_test), fill(_has_simplex_re(dm_test), n_test)
    for j in 1:n_test, re in re_names, lvl in _cv_levels(get_re_groups(get_individuals(dm_test)[j]), re)
        t = get(level_train, (re, lvl), nothing)
        if haskey(fixed_maps, re) && haskey(getfield(fixed_maps, re), lvl)
            getfield(pins, re)[lvl] = getfield(fixed_maps, re)[lvl]
        elseif t === nothing
            fresh[j] = unseen_re_mode == :montecarlo
        else
            v = _cv_float(_cv_level_value(η_train_vec[t[1]], re, t[3], t[2]))
            all(isfinite, v) ? (getfield(pins, re)[lvl] = v) : (drawn[j] = true)
            seen_re_mode == :conditional && (drawn[j] = true)
        end
    end
    all_scored(j) = score_rows === nothing || all(score_rows[obs_rows_test[j]])
    new = filter(j -> fresh[j] && !drawn[j] && all_scored(j), 1:n_test)
    new_lls = _cv_new_person_lls(dm_test, θu, pins, new, ll_cache_test)
    n_drawn = count(fresh) - length(new_lls)
    n_drawn == 0 || @warn "fit_cv: the new random-effect levels of $(n_drawn) of $(n_test) test individuals are integrated with the $(n_mc_samples) draws only (individuals that share a new level, partly scored individuals, simplex-valued random effects, or trained levels with seen_re_mode = :conditional). With few draws their scores are too low on average; compare them with those of a larger n_mc_samples."

    # Aggregate across samples: logsumexp for loglikelihood, mean for predicted_mean/loss
    result_dfs = DataFrame[]
    n_failed_draws = 0
    n_failed_inds = 0
    for j in 1:n_test
        s0 = findfirst(s -> !isempty(all_dfs[s][j]), 1:n_mc_samples)
        if s0 === nothing
            n_failed_draws += n_mc_samples
            n_failed_inds += 1
            continue
        end
        base_df = all_dfs[s0][j]
        n_rows = nrow(base_df)

        ll_acc = -Inf                      # logsumexp over draws of the subject sum
        n_valid_draws = 0
        mean_acc = fill(0.0, n_rows)
        mean_cnt = fill(0, n_rows)
        loss_acc = hasproperty(base_df, :loss) ? fill(0.0, n_rows) : nothing
        loss_cnt = loss_acc !== nothing ? fill(0, n_rows) : nothing

        for s in 1:n_mc_samples
            df_s = all_dfs[s][j]
            nrow(df_s) == n_rows || continue   # ODE failure → contributes 0 probability
            draw_ll = 0.0
            for r in 1:n_rows
                draw_ll += df_s[r, :loglikelihood]
            end
            if !isnan(draw_ll)
                ll_acc = logaddexp(ll_acc, draw_ll)
                n_valid_draws += 1
            end
            for r in 1:n_rows
                pm = df_s[r, :predicted_mean]
                if !isnan(pm)
                    mean_acc[r] += pm
                    mean_cnt[r] += 1
                end
                if loss_acc !== nothing && hasproperty(df_s, :loss)
                    lv = Float64(df_s[r, :loss])
                    if !isnan(lv)
                        loss_acc[r] += lv
                        loss_cnt[r] += 1
                    end
                end
            end
        end

        df_out = copy(base_df)
        df_out[!, :loglikelihood] = if n_valid_draws == 0
            fill(NaN, n_rows)              # no usable draw → drop the whole individual
        else
            joint_ll = get(new_lls, j, NaN)
            isfinite(joint_ll) || (joint_ll = ll_acc - log(n_mc_samples))
            [r == 1 ? joint_ll : 0.0 for r in 1:n_rows]
        end
        df_out[!, :predicted_mean] = [
            mean_cnt[r] > 0 ? mean_acc[r] / mean_cnt[r] : NaN
                for r in 1:n_rows
        ]
        if loss_acc !== nothing
            df_out[!, :loss] = [
                loss_cnt[r] > 0 ? loss_acc[r] / loss_cnt[r] : NaN
                    for r in 1:n_rows
            ]
        end
        n_failed_draws += n_mc_samples - n_valid_draws
        push!(result_dfs, df_out)
    end

    # A failed draw contributes zero probability and stays in the denominator (#332);
    # say how much of the requested Monte Carlo budget was actually usable.
    n_failed_draws == 0 || @warn "fit_cv: $(n_failed_draws) of $(n_mc_samples * n_test) Monte Carlo draws could not be evaluated and contributed zero probability to the predictive likelihood; $(n_failed_inds) test individual(s) lost every draw and are omitted from the fold."

    return isempty(result_dfs) ? DataFrame() : vcat(result_dfs...)
end

# ── fit_cv ────────────────────────────────────────────────────────────────────

# Per-observation loss failures degrade to NaN by design (one bad row should not abort a
# fold), which meant a wrong-arity or non-numeric callback silently produced an all-NaN
# loss column. Check the contract once, up front, instead (#220).
function _validate_cv_loss(cv_spec::CVSpec, loss; ode_args::Tuple = (), ode_kwargs::NamedTuple = NamedTuple())
    probe_in = _cv_loss_probe(cv_spec.dm; ode_args = ode_args, ode_kwargs = ode_kwargs)
    # No outcome distribution could be computed (e.g. a failed ODE solve at the initial
    # values): check the arity only rather than probe with a family the model lacks.
    if probe_in === nothing
        any(m -> m.nargs == 3 || m.isva, methods(loss)) ||
            error("The cv `loss` callback must take two arguments, `(distribution, observation)`, and return a real number. Got $(repr(loss)).")
        return nothing
    end
    d, y = probe_in
    applicable(loss, d, y) ||
        error("The cv `loss` callback must take two arguments, `(distribution, observation)`, and return a real number; it has no method for $(nameof(typeof(d))) and $(typeof(y)). Got $(repr(loss)).")
    probe = try
        loss(d, y)
    catch e
        error("The cv `loss` callback threw on a probe call `loss($(d), $(y))`: $(sprint(showerror, e))")
    end
    probe isa Real ||
        error("The cv `loss` callback must return a real number; a probe call returned $(repr(probe))::$(typeof(probe)).")
    return nothing
end

# Probe with the model's own first outcome distribution and observed value, so losses
# specific to that family (d.p, typed methods) pass; `nothing` where none is at hand.
function _cv_loss_probe(dm::DataModel; ode_args::Tuple = (), ode_kwargs::NamedTuple = NamedTuple())
    model = get_model(dm)
    get_de(model) === nothing || return _cv_loss_probe_de(dm, ode_args, ode_kwargs)
    col = first(get_obs_cols(dm))
    y = findfirst(!_obs_is_missing, _get_col(get_df(dm), col))
    y === nothing && return nothing
    obs = try
        _probe_first_observation_distributions(
            model, get_df(dm); primary_id = get_primary_id(dm),
            time_col = get_time_col(dm), evid_col = dm.config.evid_col
        )
    catch e
        e isa InterruptException && rethrow()
        return nothing
    end
    hasproperty(obs, col) || return nothing
    return (getproperty(obs, col), _get_col(get_df(dm), col)[y])
end

# Outcome distributions of a DE model need the ODE solution: evaluate individuals at the
# initial values and prior-mean random effects and record the first `(dist, y)` pair the
# scoring code would hand to the loss. `nothing` when none can be computed.
function _cv_loss_probe_de(dm::DataModel, ode_args::Tuple, ode_kwargs::NamedTuple)
    return try
        model = get_model(dm)
        θ0 = get_θ0_untransformed(get_fixed(model))
        re_names = get_re_names(get_random(model))
        η = isempty(re_names) ? nothing : _cv_population_eta(dm, θ0, re_names, NamedTuple())
        cache = build_ll_cache(
            dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
            serialization = EnsembleSerial(), force_saveat = true
        )
        probe = Ref{Any}(nothing)
        capture = (d, y) -> (probe[] === nothing && (probe[] = (d, y)); 0.0)
        for j in eachindex(get_individuals(dm))
            _eval_individual_obs(dm, j, θ0, η === nothing ? ComponentArray() : η[j], cache, capture)
            probe[] === nothing || break
        end
        probe[]
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
end

# One fold of `fit_cv`. The fold DataModels are rebuilt from rows, so their types depend on
# the data and are not inferable here. Inference of the fit and the scoring at those
# abstract types can explore the generic ODE and estimation code for longer than 20
# minutes on a first call (#537). `invokelatest` hides both calls from inference; they
# are compiled for the runtime types, as a direct `fit_model` call would be.
function _cv_run_fold(cv_spec::CVSpec, f::Int, method::Union{FittingMethod, Tuple}, args, kwargs, opts::NamedTuple)
    dm_ref = cv_spec.dm
    # Observation folds: evaluate on train ∪ test rows and score only the test rows.
    # Held-out observations then see the same history the training observations
    # provide (the HMM filter is carried through them) instead of restarting the
    # sequence at the test rows (#226).
    eval_rows, score_rows = if cv_spec.kind == :observation
        rows = sort(unique(vcat(cv_spec.train_rows[f], cv_spec.test_rows[f])))
        test_set = Set(cv_spec.test_rows[f])
        (rows, BitVector(r ∈ test_set for r in rows))
    else
        (cv_spec.test_rows[f], nothing)
    end
    _cv_rows_unweighted(dm_ref, cv_spec.train_rows[f]) &&
        throw(ArgumentError("fit_cv: the training set of fold $f has no individual with positive weight."))
    if _cv_rows_unweighted(dm_ref, eval_rows)
        @warn "fit_cv: fold $f holds only zero-weight test individuals and is not scored."
        return CVFoldResult{Nothing}(f, NaN, DataFrame(fold = Int[]), nothing, missing)
    end
    dm_test = _rebuild_dm(dm_ref, eval_rows)
    dm_train = _cv_train_dm(cv_spec, f, eval_rows)
    held = _cv_masked_rows(cv_spec, f, eval_rows)
    constants_re_f = _cv_fold_constants_re(dm_train, opts.constants_re)

    base_kw = (
        store_data_model = false, ode_args = opts.ode_args, ode_kwargs = opts.ode_kwargs,
        rng = opts.train_rngs[f],
    )
    # `fit_model` stops with an error for a method that cannot pin levels
    fit_kw = isempty(constants_re_f) ? base_kw : merge(base_kw, (constants_re = constants_re_f,))
    res_fit = if opts.multistart === nothing
        Base.invokelatest(fit_model, dm_train, method, args...; fit_kw..., kwargs...)
    else
        # a user's `rng` object would advance from fold to fold, and be raced by threaded folds
        ms = opts.multistart
        ms.rng === nothing || (ms = _with_fields(ms, (; rng = copy(ms.rng))))
        Base.invokelatest(fit_model, ms, dm_train, method, args...; fit_kw..., kwargs...)
    end
    res_train = res_fit isa MultistartFitResult ? get_multistart_best(res_fit) : res_fit
    obs_df = Base.invokelatest(
        _cv_score_fold, dm_train, dm_test, res_train, f, score_rows, held, constants_re_f, opts
    )::DataFrame

    insertcols!(obs_df, 1, :fold => fill(f, nrow(obs_df)))
    if opts.use_weights && nrow(obs_df) > 0
        obs_df[!, :weight] = Float64[
            _ind_wv(dm_test, dm_test.id_index[id])
                for id in obs_df[!, :individual]
        ]
    end

    # A fold can score nothing at all (every outcome missing, every ODE solve
    # failed): keep the empty frame instead of indexing a column that is not there.
    ll_all = "loglikelihood" ∈ names(obs_df) ? obs_df[!, :loglikelihood] : Float64[]
    ok = .!isnan.(ll_all)
    ll_finite = ll_all[ok]
    n_dropped = length(ll_all) - length(ll_finite)
    n_dropped == 0 ||
        @warn "fit_cv: fold $f scored $(length(ll_finite)) of $(length(ll_all)) held-out observations; $(n_dropped) could not be evaluated (NaN) and were dropped from the fold total. A model that rules an observation out scores -Inf and is kept."
    test_ll = if isempty(ll_finite)
        NaN
    elseif opts.use_weights
        sum(obs_df[ok, :weight] .* ll_finite)
    else
        sum(ll_finite)
    end

    fit_res = opts.store_results ? res_fit : nothing
    return CVFoldResult{typeof(fit_res)}(f, test_ll, obs_df, fit_res, _cv_converged(res_train))
end

_cv_converged(res) = (c = get_converged(res); c isa Bool ? c : missing)

# Per-observation scores of the held-out rows of fold `f` under the training fit.
function _cv_score_fold(
        dm_train::DataModel, dm_test::DataModel, res_train, f::Int,
        score_rows, held, constants_re_f::NamedTuple, opts::NamedTuple
    )
    (; loss, constants_re, seen_re_mode, unseen_re_mode) = opts
    θu = get_params(res_train; scale = :untransformed)
    ll_cache_test = build_ll_cache(
        dm_test; ode_args = opts.ode_args, ode_kwargs = opts.ode_kwargs,
        serialization = EnsembleSerial(), force_saveat = true
    )
    re_names = get_re_names(get_random(get_model(dm_train)))
    isempty(re_names) && return _cv_collect_obs(dm_test, θu, nothing, ll_cache_test, loss, score_rows)
    cr = _res_constants_re(res_train, constants_re_f)
    return if get_result(res_train) isa PooledResult
        # Pooled/PooledMap: plug-in η from each test individual's covariates
        _cv_evaluate_pooled(dm_test, res_train, θu, ll_cache_test, loss, score_rows)
    elseif !_cv_has_re_support(res_train)
        # MCMC/VI results carry no empirical-Bayes modes, so predictions are made at
        # the RE prior location. Say so rather than letting seen_re_mode look honored
        # (#229).
        @warn "fit_cv: $(nameof(typeof(get_result(res_train)))) fits provide no empirical-Bayes random effects; test predictions use the random-effect prior mean and seen_re_mode/unseen_re_mode do not apply. Refit with Laplace/FOCEI/GHQuadrature/SAEM/MCEM for random-effect-aware cross-validation." maxlog = 1
        η_pop = _cv_population_eta(dm_test, θu, re_names, constants_re)
        _cv_collect_obs(dm_test, θu, η_pop, ll_cache_test, loss, score_rows)
    elseif seen_re_mode == :ebe && unseen_re_mode == :mean
        _cv_evaluate_ebe(
            dm_train, dm_test, res_train, θu, ll_cache_test, loss, cr, score_rows,
            constants_re, held
        )
    else
        _cv_evaluate_mc(
            dm_train, dm_test, res_train, θu, ll_cache_test, loss,
            seen_re_mode, unseen_re_mode, opts.n_mc_samples,
            opts.fold_rngs[f], re_names, cr, score_rows, constants_re, held
        )
    end
end

"""
    fit_cv(cv_spec, method, args...;
           seen_re_mode=:ebe, unseen_re_mode=:mean,
           n_mc_samples=100, store_results=false, loss=nothing,
           fold_serialization=EnsembleSerial(), rng=Xoshiro(42),
           constants_re=NamedTuple(), ode_args=(), ode_kwargs=NamedTuple(),
           kwargs...)
    fit_cv(multistart::Multistart, cv_spec, method, args...; kwargs...)

Fit `method` on each training fold defined by `cv_spec` and evaluate predictive
performance on the held-out test set. All `kwargs` are forwarded to
[`fit_model`](@ref). `method` can be a chain of methods, which then runs in every fold.

With a [`Multistart`](@ref), in the argument order of [`fit_model`](@ref), every fold runs its own multistart on
its training data and is scored with the best run, so the cost is folds times starts; with `store_results = true`
the fold holds the [`MultistartFitResult`](@ref). The starts are sampled with the `rng` of the `Multistart`,
the same in every fold and call (each fold ranks them on its own training data if `n_draws_requested > n_draws_used`);
`rng` of `fit_cv` seeds the fits. Folds and starts both run threaded if
`fold_serialization` and the `serialization` of the `Multistart` say so. `MCMC` and `penalty = :cv` throw an
`ArgumentError`.

# Keyword Arguments
- `seen_re_mode`: prediction strategy for individuals present in the training
  set.  `:ebe` uses the empirical Bayes estimate (MAP of posterior); `:conditional`
  integrates over `n_mc_samples` draws from `p(b|y_train, θ̂)`, taken as in
  [`sample_random_effects`](@ref) (for Laplace-type fits the Gaussian approximation
  restricted to the support of bounded random effects).
- `unseen_re_mode`: prediction strategy for individuals absent from training.
  `:mean` plugs in the RE prior mean (zero for zero-mean priors), the value of
  `predict(re_mode = :population)`; `:montecarlo`
  integrates over the RE prior `p(b|θ̂)`.
- `n_mc_samples`: number of MC draws when either mode is `:conditional` or
  `:montecarlo`. The score of a test person with a new random-effect level is not taken from
  these draws but from importance sampling around the mode of the person, with its trained levels
  at their training modes and a standard error of about 0.05. The draws are still used, with a warning, for
  persons who share a new level, for partly scored persons, for simplex-valued random effects, and for
  persons with a trained level when `seen_re_mode = :conditional`. With few draws such a score is
  too low on average, because it is the logarithm of a mean over the draws; compare it with that
  of a larger `n_mc_samples`.
- `store_results`: if `true`, each [`CVFoldResult`](@ref) stores the full
  `FitResult` from that fold.
- `loss`: optional `(dist, y) -> scalar` function. When provided, a `:loss`
  column is added to `obs_scores`.
- `fold_serialization`: controls fold-level parallelism. Use `EnsembleThreads()`
  to evaluate folds concurrently.
- `constants_re`: fix specific RE levels on the natural scale. A pinned level keeps its
  value when it is scored for a held-out individual.
- `weighted`: when the `DataModel` has batch or likelihood weights (see [`get_weights`](@ref) and
  [`get_likelihood_weights`](@ref)) and this is `true` (default), each held-out individual's
  scores are multiplied by its weight `w·v` in the fold totals, and `mean_obs_loglikelihood` divides the weighted sum by the
  summed weights of the scored observations. A `:weight` column is added to
  `obs_scores`. `false` gives unweighted scores. The training fits are weighted either way.

The Monte-Carlo modes (`:conditional`/`:montecarlo`) score each test individual by its
joint predictive marginal `log( (1/S) Σ_s Π_r p(y_r|b_s) )`, not by a sum of
per-observation predictive densities. That value is stored on the individual's first row
of `obs_scores` with `0.0` on its remaining rows, so fold totals and
`mean_obs_loglikelihood` keep summing correctly while a single `:loglikelihood` entry is
no longer a per-observation quantity in these modes.

With `seen_re_mode=:ebe, unseen_re_mode=:mean` each random effect's level is resolved
separately, so a crossed test individual keeps the trained value for every level it shares
with the training fold and falls back to the prior only for genuinely new levels. The
Monte-Carlo modes (`:conditional`/`:montecarlo`) resolve levels the same way.

`MCMC`/`VI` fits carry no empirical-Bayes random effects; their test predictions are made at
the random-effect prior mean and `seen_re_mode`/`unseen_re_mode` do not apply (a warning is
emitted). Refit with an EBE-based estimator for random-effect-aware cross-validation.

[`Pooled`](@ref)/[`PooledMap`](@ref) fits evaluate every test individual — seen or
unseen — at the deterministic plug-in η computed from that individual's covariates
with the strategies resolved by the training fit; `seen_re_mode`/`unseen_re_mode`
do not apply and must be left at their defaults.

A warning names the folds whose training fit did not converge (`converged` in
[`CVFoldResult`](@ref)). Their scores are included.

Returns a [`CVResult`](@ref).
"""
function fit_cv(
        cv_spec::CVSpec, methods::Union{FittingMethod, _MethodChain}, args...;
        seen_re_mode::Union{Symbol, AbstractString} = :ebe,
        unseen_re_mode::Union{Symbol, AbstractString} = :mean,
        n_mc_samples::Int = 100,
        store_results::Bool = false,
        loss::Union{Nothing, Function} = nothing,
        fold_serialization::SciMLBase.EnsembleAlgorithm = EnsembleSerial(),
        rng::AbstractRNG = _default_rng(),
        constants_re::Union{NamedTuple, AbstractDict} = NamedTuple(),
        ode_args::Tuple = (),
        ode_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        weighted::Bool = true,
        _multistart::Union{Nothing, Multistart} = nothing,
        kwargs...
    )
    chain = _method_or_chain(methods)
    method = last(_stages(chain))
    _check_re_correlation(cv_spec.dm, "fit_cv")
    _check_serialization(fold_serialization, "fold_serialization")
    constants_re = _normalize_constants_re(cv_spec.dm, _as_namedtuple(constants_re))
    ode_kwargs = _as_namedtuple(ode_kwargs)
    use_weights = weighted &&
        (get_weights(cv_spec.dm) !== nothing || get_likelihood_weights(cv_spec.dm) !== nothing)
    seen_re_mode = _as_symbol(seen_re_mode)
    unseen_re_mode = _as_symbol(unseen_re_mode)
    seen_re_mode ∈ (:ebe, :conditional) ||
        error("seen_re_mode must be :ebe or :conditional, got $seen_re_mode")
    unseen_re_mode ∈ (:mean, :montecarlo) ||
        error("unseen_re_mode must be :mean or :montecarlo, got $unseen_re_mode")
    n_mc_samples >= 1 ||
        error("n_mc_samples must be >= 1; got $(n_mc_samples).")
    loss === nothing ||
        _validate_cv_loss(cv_spec, loss; ode_args = ode_args, ode_kwargs = ode_kwargs)
    if method isa Pooled || method isa PooledMap
        (seen_re_mode == :ebe && unseen_re_mode == :mean) ||
            error(
            "Pooled/PooledMap cross-validation evaluates the deterministic plug-in " *
                "η for every test individual; seen_re_mode/unseen_re_mode do not apply."
        )
    end

    n_folds = cv_spec.n_folds
    # Two independent streams per fold: the training fit must be reproducible from the
    # supplied `rng`, and the predictive draws must not shift with how many numbers the
    # training algorithm consumed (#334).
    child_rngs = _spawn_child_rngs(rng, 2 * n_folds)
    opts = (
        seen_re_mode = seen_re_mode, unseen_re_mode = unseen_re_mode,
        n_mc_samples = n_mc_samples, store_results = store_results, loss = loss,
        constants_re = constants_re, ode_args = ode_args, ode_kwargs = ode_kwargs,
        use_weights = use_weights, multistart = _multistart, train_rngs = child_rngs[1:n_folds],
        fold_rngs = child_rngs[(n_folds + 1):(2 * n_folds)],
    )

    fold_results = if fold_serialization isa SciMLBase.EnsembleSerial
        [_cv_run_fold(cv_spec, f, chain, args, kwargs, opts) for f in 1:n_folds]
    else
        buf = Vector{CVFoldResult}(undef, n_folds)
        _greedy_foreach(n_folds, Threads.nthreads()) do f, _
            buf[f] = _cv_run_fold(cv_spec, f, chain, args, kwargs, opts)
        end
        buf
    end

    unconverged = [fr.fold for fr in fold_results if fr.converged === false]
    why = method isa MCMC ? "the chains disagree or have too few effective draws there" : "these parameters are not the optimum"
    isempty(unconverged) ||
        @warn "fit_cv: the training fit did not converge in $(length(unconverged)) of $(n_folds) folds ($(join(unconverged, ", "))); their scores are included, although $(why)."

    # A fold that scored nothing has no score columns.
    scored_dfs = [fr.obs_scores for fr in fold_results if nrow(fr.obs_scores) > 0]
    all_scores = isempty(scored_dfs) ? DataFrame() : vcat(scored_dfs...; cols = :union)
    ll_vec = [fr.test_loglikelihood for fr in fold_results]
    ll_valid = filter(!isnan, ll_vec)
    # Folds hold unequal numbers of observations, so the mean of fold totals depends on
    # the split; report the per-observation score alongside it (#226).
    ok = nrow(all_scores) == 0 ? BitVector() : .!isnan.(all_scores[!, :loglikelihood])
    scored = nrow(all_scores) == 0 ? Float64[] : all_scores[ok, :loglikelihood]
    mean_obs = if isempty(scored)
        NaN
    elseif use_weights
        w_scored = all_scores[ok, :weight]
        sum(w_scored .* scored) / sum(w_scored)
    else
        sum(scored) / length(scored)
    end

    return CVResult(
        cv_spec, fold_results, all_scores,
        isempty(ll_valid) ? NaN : mean(ll_valid),
        length(ll_valid) >= 2 ? std(ll_valid) : NaN,
        mean_obs,
        length(scored)
    )
end

function fit_cv(
        ms::Multistart, cv_spec::CVSpec, methods::Union{FittingMethod, _MethodChain}, args...; kwargs...
    )
    any(m -> _base_method(m) isa MCMC, _stages(_method_or_chain(methods))) &&
        throw(ArgumentError("fit_cv: Multistart does not apply to MCMC, which has no best run. Call fit_cv without it."))
    isempty(_auto_penalty_names(get(kwargs, :penalty, NamedTuple()), :cv)) ||
        throw(ArgumentError("fit_cv: with a Multistart, penalty = :cv is not available. Use :auto or a number."))
    return fit_cv(cv_spec, methods, args...; _multistart = ms, kwargs...)
end
