export SaemixMH

using Distributions
using LinearAlgebra
using Random

# ---------------------------------------------------------------------------
# Public sampler type
# ---------------------------------------------------------------------------

"""
    SaemixMH(; n_kern1=2, n_kern2=2, n_kern3=2, n_learned=0, level_shift=true,
               proba_mcmc=0.4, stepsize_rw=0.4, rw_init=0.5,
               cold_start_sweeps=50, target_accept=nothing, adapt_rate=nothing)

Saemix-style lightweight MH sampler for the SAEM/MCEM E-step.

Implements the first three MCMC kernels used by the saemix R package:

- **Kernel 1** (`n_kern1` steps): independent proposal from the current RE prior
  `p(η|θ)`.  Acceptance uses only the *likelihood ratio* — no prior term because
  the proposal equals the prior.  Efficient when the posterior is close to the
  prior (early SAEM iterations or weakly informative data).

- **Kernel 2** (`n_kern2` steps): per-level coordinate-wise random-walk in the
  bijected (z) proposal space, with a log-Jacobian acceptance correction.
  Acceptance uses the full log-joint ratio. Proposal scales follow saemix's
  `domega2[:, 1]` adaptation rule, per level and with a decreasing gain (see `stepsize_rw`).

- **Kernel 3** (`n_kern3` steps): block random-walk kernel with the same
  iteration-dependent block-size schedule as saemix. Proposal scales follow
  saemix's `domega2[:, nrs2]` adaptation rule for the active block size, adapted as in
  kernel 2.

Random effects that belong to the same individuals (for example several scalar random effects
grouped by the same column) form one vector, as the individual parameters of a subject in
saemix: kernel 1 also proposes all of them at once from their priors, and the blocks of
kernel 3 run across them. Kernel 2 moves one coordinate at a time. Simplex-valued random
effects (`Dirichlet`, `MvLogitNormal`) are not part of such a vector; kernels 2 and 3 move them in
their additive log-ratios.

Normal random effects of two grouping levels that enter the model only as a sum
(`η_site + η_id`) are also moved against each other: each sweep ends with one exact draw of the shift between
them, which leaves the likelihood unchanged and needs no evaluation of it.

Like `AdaptiveNoLimitsMH()` and unlike Turing samplers (`MH()`, `NUTS()`), `SaemixMH` does
**not** go through Turing.jl.  It operates directly on the flat b-vector using `_loglikelihood_individual`,
eliminating interpreter and compilation overhead.

# Keyword Arguments

- `n_kern1::Int = 2`: prior-proposal steps per sweep. An E-step runs `mcmc_steps` sweeps.
- `n_kern2::Int = 2`: per-level RW steps per sweep.
- `n_kern3::Int = 2`: block RW steps per sweep, matching saemix default.
  With all three counts 0 the chains never move (a warning is emitted), so SAEM/MCEM
  estimates stay at the initial random effects.
- `n_learned::Int = 0`: steps per sweep that propose all random effects of the same individuals at once
  from a normal distribution learned from the past draws of the chain. From iteration 50 they replace
  kernel 3, unless fewer than one in five is accepted. Learning ends at iteration 306, so that the later
  draws come from fixed proposals. At most 20 random effects per vector; other models keep kernel 3.
  The default sampler of [`SAEM`](@ref) uses 4. From then on the automatic number of sweeps of [`SAEM`](@ref) is one for these individuals.
- `level_shift::Bool = true`: move the effects of two grouping levels against each other, see above. [`SAEM`](@ref) and
  [`MCEM`](@ref) then also center the mean of such a sum on the effect of the second level after each M-step, and SAEM
  counts the levels of a fully crossed design as independent units for its automatic chains and sweeps.
- `proba_mcmc::Float64 = 0.4`: saemix acceptance-rate target. A lower value gives longer steps: use 0.1 when
  the likelihood jumps in a random effect, as with a random lag time before a bolus dose.
- `stepsize_rw::Float64 = 0.4`: initial gain of saemix's multiplicative adaptation of the
  proposal scales; `0` turns the adaptation off. saemix keeps one scale per random effect,
  adapted with a constant gain to the acceptance rate over all subjects. Here every level
  adapts its own scales, where a constant gain would bias the draws, so the gain decreases:
  it is `stepsize_rw * min(1, 20 / j)^0.7` at the `j`-th adaptation of a scale. The count
  continues across E-steps and starts anew when a chain is restarted (`warm_start = false`).
- `rw_init::Float64 = 0.5`: saemix initial RW scale multiplier.
- `cold_start_sweeps::Int = 50`: burn-in sweeps run, and discarded, each time an existing
  chain is replaced by a new one started from a prior draw. This happens with
  `warm_start = false` (SAEM, MCEM) at every E-step after the
  first, so each of these E-steps costs `cold_start_sweeps` sweeps more than with the
  default `warm_start = true`, which keeps the chains and runs no burn-in.
  `sample_random_effects` runs one chain, whose burn-in is its keyword `n_adapt`.

Backward-compatible aliases:

- `target_accept` maps to `proba_mcmc` when provided.
- `adapt_rate` maps to `stepsize_rw` when provided.

# Example

```julia
res = fit_model(dm, SAEM(;
    sampler    = SaemixMH(),
    mcmc_steps = 1,          # 1 sweep applies kernels 1-3 once
    maxiters   = 300,
    builtin_stats = :closed_form,
    re_cov_params = (; η = :τ)
))
```
"""
struct SaemixMH
    n_kern1::Int
    n_kern2::Int
    n_kern3::Int
    proba_mcmc::Float64
    stepsize_rw::Float64
    rw_init::Float64
    cold_start_sweeps::Int
    n_learned::Int
    level_shift::Bool
end
_level_shift(s::SaemixMH) = s.level_shift
_level_shift(::Any) = false

function SaemixMH(;
        n_kern1::Int = 2,
        n_kern2::Int = 2,
        n_kern3::Int = 2,
        proba_mcmc::Real = 0.4,
        stepsize_rw::Real = 0.4,
        rw_init::Real = 0.5,
        cold_start_sweeps::Int = 50,
        n_learned::Int = 0,
        level_shift::Bool = true,
        target_accept = nothing,
        adapt_rate = nothing
    )
    p_mcmc = Float64(isnothing(target_accept) ? proba_mcmc : target_accept)
    step_rw = Float64(isnothing(adapt_rate) ? stepsize_rw : adapt_rate)
    rw_init = Float64(rw_init)
    min(n_kern1, n_kern2, n_kern3) >= 0 ||
        throw(ArgumentError("SaemixMH: n_kern1, n_kern2, n_kern3 must be >= 0."))
    n_learned >= 0 || throw(ArgumentError("SaemixMH: n_learned must be >= 0, got $n_learned."))
    n_kern1 + n_kern2 + n_kern3 == 0 &&
        @warn "SaemixMH: n_kern1 = n_kern2 = n_kern3 = 0, so the chains never move and SAEM/MCEM estimates are biased."
    0 < p_mcmc <= 1 || throw(ArgumentError("SaemixMH: proba_mcmc must be in (0, 1], got $p_mcmc."))
    step_rw >= 0 || throw(ArgumentError("SaemixMH: stepsize_rw must be >= 0, got $step_rw."))
    rw_init > 0 || throw(ArgumentError("SaemixMH: rw_init must be > 0, got $rw_init."))
    cold_start_sweeps >= 0 ||
        throw(ArgumentError("SaemixMH: cold_start_sweeps must be >= 0, got $cold_start_sweeps."))
    return SaemixMH(n_kern1, n_kern2, n_kern3, p_mcmc, step_rw, rw_init, cold_start_sweeps, n_learned, level_shift)
end

# ---------------------------------------------------------------------------
# Per-level pre-computed metadata
# ---------------------------------------------------------------------------

# One entry per free RE level in the batch.  Built once during init and reused
# across SAEM iterations.
struct _SaemixMHLevel
    ri::Int              # RE group index (1-based into re_names)
    li::Int              # level index within that RE group
    range::UnitRange{Int}   # slice of flat b for this level
    rep_ind::Int              # representative individual index (const_cov access)
    dim::Int              # dimensionality (1 for scalar RE)
    is_scalar::Bool             # true only for univariate dists (value fed to logpdf is scalar)
    group_pos::Vector{Int}      # positions into batch_info.inds that use this level
    re_type::Symbol           # distribution type symbol (for bijection dispatch)
end

# ---------------------------------------------------------------------------
# State (preserved across SAEM iterations)
# ---------------------------------------------------------------------------

# Levels carried by the same individuals: the η vector of a subject in saemix. Moves of one
# level at a time cannot follow a ridge of the conditional density that runs across several
# random effects, so kernels 1 and 3 also move the block as a whole (#637).
struct _SaemixMHBlock
    levels::Vector{Int}               # indices into `levels`
    coords::Vector{Tuple{Int, Int}}   # (level, coordinate) of each entry
    domega2::Matrix{Float64}          # RW scales, indexed by (entry, block size)
    n_adapt::Matrix{Int}
    plp::Vector{Float64}              # prior log-pdf per level at the proposal
end

# Independence proposals from the running mean and covariance of the chain's own draws, on the
# scale of the normal. `μ0`, `Ω0`: running mean of the prior moments in force; the proposal keeps
# the likelihood part and takes the prior part from the current θ.
mutable struct _SaemixMHLearned
    blk::_SaemixMHBlock
    t::Int
    m::Vector{Float64}
    S::Matrix{Float64}
    μ0::Vector{Float64}
    Ω0::Matrix{Float64}
    tP::Int                           # `t` at which P and h were computed
    P::Matrix{Float64}                # likelihood part of the learned precision ...
    h::Vector{Float64}                # ... and of precision times mean
    rate::Float64                     # running acceptance rate while learning
    # workspace: prior at the current θ with its factor; factor and centre of the proposal; draws
    μ::Vector{Float64}
    Ω::Matrix{Float64}
    L0::Matrix{Float64}
    K::Matrix{Float64}
    c::Vector{Float64}
    z::Vector{Float64}
    x::Vector{Float64}
    w::Vector{Float64}
end

# Levels of normal random effects of two grouping columns that enter the model only as sums: adding
# `sign * d[sum]` to every listed coordinate leaves each likelihood unchanged.
struct _SaemixMHShift
    levels::Vector{Int}                             # indices into `levels`
    terms::Vector{Vector{Tuple{Int, Int, Int}}}     # per level: (coordinate, sum, sign +1 or -1)
    n_sums::Int
end

mutable struct _SaemixMHState
    b::Vector{Float64}         # current flat b (all free RE levels)
    b_prop::Vector{Float64}         # preallocated proposal buffer (same length as b)
    indiv_ll::Vector{Float64}         # obs log-lik per individual (indexed by pos in inds)
    level_plp::Vector{Float64}         # prior log-pdf per free level
    levels::Vector{_SaemixMHLevel}  # pre-built level metadata
    domega2::Vector{Matrix{Float64}} # per-level saemix RW scales, indexed by (dim, block_size)
    n_adapt::Vector{Matrix{Int}}    # number of adaptations of each domega2 entry
    ll_scratch::Vector{Float64}     # per-proposal lls for multi-individual levels
    blocks::Vector{_SaemixMHBlock}  # levels moved jointly (two or more per block)
    in_block::Vector{Bool}          # per level: member of a block
    shifts::Vector{_SaemixMHShift}  # levels shifted against each other
    n_accept::Int
    n_total::Int
    # (θ, b, data model) of the last `_saemixmh_sync_ll!`: the next E-step takes `indiv_ll`
    # as it is when it starts there (#642)
    ll_θ::Vector{Float64}
    ll_b::Vector{Float64}
    ll_dm::UInt
    learned::Vector{_SaemixMHLearned}
    all_learned::Bool               # the learned proposals replaced kernel 3 in the last sweep
end

# True when a sampler chain state certifies that its current sample has a finite
# log-density at the E-step θ. A `_SaemixMHState` carries the per-individual observation
# log-likelihoods and per-level prior log-densities of its current sample (re-synced to θ at
# the start of every E-step and updated on every acceptance), so SAEM's bad-batch check can
# skip re-solving the model for it. Other states are never certified.
_saem_chain_state_finite(state) = false
function _saem_chain_state_finite(state::_SaemixMHState)
    return all(isfinite, state.indiv_ll) && all(isfinite, state.level_plp)
end

# ---------------------------------------------------------------------------
# Init helpers
# ---------------------------------------------------------------------------

# Draw an initial b from the RE priors.
function _saemixmh_init_b!(
        b::Vector{Float64},
        levels::Vector{_SaemixMHLevel},
        dm::DataModel,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        rng::AbstractRNG,
        re_names::Vector{Symbol}
    )
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = cache.model_funs
    helpers = cache.helpers
    for lv in levels
        re = re_names[lv.ri]
        const_cov = get_const_cov(get_individuals(dm)[lv.rep_ind])
        dists = dists_builder(θ_re, const_cov, model_funs, helpers)
        dist = getproperty(dists, re)
        rng_draw = rand(rng, dist)
        r = lv.range
        if lv.dim == 1
            b[first(r)] = Float64(rng_draw isa AbstractVector ? rng_draw[1] : rng_draw)
        else
            for k in 1:(lv.dim)
                b[r[k]] = Float64(rng_draw isa AbstractVector ? rng_draw[k] : rng_draw)
            end
        end
    end
    return b
end

# Compute initial per-individual obs log-likelihood.
function _saemixmh_init_indiv_ll!(
        indiv_ll::Vector{Float64},
        dm::DataModel,
        batch_info::REBatchInfo,
        θ_re::ComponentArray,   # pre-symmetrized by the caller
        const_cache::REConstantsCache,
        cache::_LLCache,
        b::Vector{Float64},
        xtab = nothing
    )
    for (pos, i) in enumerate(get_inds(batch_info))
        η_ind = _build_eta_ind(dm, i, batch_info, b, const_cache, θ_re)
        indiv_ll[pos] = _loglikelihood_individual(dm, i, θ_re, η_ind, cache, _tab_rf(xtab, i))
    end
    return indiv_ll
end

function _saemixmh_level_plp!(
        level_plp::Vector{Float64},
        levels::Vector{_SaemixMHLevel},
        dm::DataModel,
        θ_re::ComponentArray,   # pre-symmetrized by the caller
        const_cache::REConstantsCache,
        cache::_LLCache,
        b::Vector{Float64};
        anneal_sds::NamedTuple = NamedTuple(),
        xtab = nothing
    )
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = cache.model_funs
    helpers = cache.helpers
    has_anneal = !isempty(anneal_sds)
    re_names = get_re_names(get_laplace_cache(get_re_group_info(dm)))
    for (k, lv) in enumerate(levels)
        re = re_names[lv.ri]
        const_cov = get_const_cov(get_individuals(dm)[lv.rep_ind])
        dists = dists_builder(θ_re, const_cov, _tab_mf(model_funs, xtab, lv.rep_ind), helpers)
        dist = getproperty(dists, re)
        if has_anneal && haskey(anneal_sds, re)
            dist = _saem_apply_anneal_dist(dist, getfield(anneal_sds, re))
        end
        r = lv.range
        if lv.is_scalar
            level_plp[k] = _amh_logpdf(dist, b[first(r)])
        else
            level_plp[k] = _amh_logpdf(dist, view(b, r))
        end
    end
    return level_plp
end

# Build the _SaemixMHLevel list from batch_info.
function _saemixmh_build_levels(
        dm::DataModel,
        batch_info::REBatchInfo,
        re_names::Vector{Symbol}
    )
    cache = get_laplace_cache(get_re_group_info(dm))
    re_types = get_re_types(get_random(get_model(dm)))
    levels = _SaemixMHLevel[]
    for (ri, re) in enumerate(re_names)
        info = get_re_info(batch_info)[ri]
        re_type = get(re_types, re, :Unknown)
        isempty(get_levels(get_re_map(info))) && continue
        for li in eachindex(get_levels(get_re_map(info)))
            l_id = get_levels(get_re_map(info))[li]
            range = get_ranges(info)[li]
            rep = get_reps(info)[li]
            dim = get_dim(info)
            is_scalar = get_is_scalar(info)

            # which individuals (by position in batch_info.inds) use this level?
            group_pos = Int[]
            for (pos, i) in enumerate(get_inds(batch_info))
                ids_for_i = get_ind_level_ids(cache)[i][ri]
                if l_id in ids_for_i
                    push!(group_pos, pos)
                end
            end

            push!(
                levels,
                _SaemixMHLevel(ri, li, range, rep, dim, is_scalar, group_pos, re_type)
            )
        end
    end
    return levels
end

# Return the standard deviation in the bijected (z) space for a one-dimensional RE level.
# Used to initialize domega2 in the correct units — the bijection is what kernels
# 2 and 3 now propose in, so the initial step size should live in that space.
function _saemixmh_zspace_std(dist, re_type::Symbol)::Float64
    if re_type == :LogNormal
        # z = log(η) ~ Normal(μ, σ)  →  z-space std = σ
        s = try
            Float64(dist.σ)
        catch
            NaN
        end
        return isfinite(s) && s > 0 ? s : 1.0
    elseif re_type == :Exponential
        # z = log(η), log(Exp(θ)) has variance π²/6 regardless of θ
        return Float64(π) / sqrt(6.0)
    elseif re_type == :Beta
        # z = logit(η) = log X - log Y with X ~ Gamma(α), Y ~ Gamma(β) independent:
        # Var[logit(η)] = trigamma(α) + trigamma(β) exactly
        α = try
            Float64(dist.α)
        catch
            NaN
        end
        β = try
            Float64(dist.β)
        catch
            NaN
        end
        if isfinite(α) && isfinite(β) && α > 0 && β > 0
            return sqrt(SpecialFunctions.trigamma(α) + SpecialFunctions.trigamma(β))
        end
        return 1.0
    else
        # Normal and identity fallback: proposal is in natural space (MvLogNormal: that of its
        # inner normal). `only`: a one-dimensional multivariate dist has a 1-vector variance.
        v = try
            Float64(only(var(re_type == :MvLogNormal ? dist.normal : dist)))
        catch
            NaN
        end
        return isfinite(v) && v > 0 ? sqrt(v) : 1.0
    end
end

function _saemixmh_init_domega2(
        levels::Vector{_SaemixMHLevel},
        dm::DataModel,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        re_names::Vector{Symbol},
        rw_init::Float64
    )
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = cache.model_funs
    helpers = cache.helpers
    domega2 = Vector{Matrix{Float64}}(undef, length(levels))
    for (k, lv) in enumerate(levels)
        re = re_names[lv.ri]
        const_cov = get_const_cov(get_individuals(dm)[lv.rep_ind])
        dists = dists_builder(θ_re, const_cov, model_funs, helpers)
        dist = getproperty(dists, re)
        d = lv.dim
        scales = Vector{Float64}(undef, d)
        if d == 1
            scales[1] = rw_init * _saemixmh_zspace_std(dist, lv.re_type)
        else
            # Use the covariance of the *inner* normal for MvLogNormal/MvLogitNormal
            # (proposal is in z-space for those types); identity for MvNormal.
            V_dist = if lv.re_type == :MvLogNormal || lv.re_type == :MvLogitNormal
                cov(dist.normal)
            elseif lv.re_type == :Dirichlet
                # Gamma(α_j) variables divided by their sum: Var[log G_j] = trigamma(α_j)
                Diagonal(SpecialFunctions.trigamma.(dist.alpha))
            elseif _re_marginals(dist) !== nothing
                # a copula has no `cov`, and some margins (`LogitNormal`) have no `var`
                Diagonal([_saemixmh_zspace_std(m, lv.re_type)^2 for m in _re_marginals(dist)])
            else
                cov(dist)
            end
            for j in 1:min(d, size(V_dist, 1))
                v = V_dist[j, j]
                scales[j] = isfinite(v) && v > 0 ? rw_init * sqrt(v) : rw_init
            end
            for j in (size(V_dist, 1) + 1):d
                scales[j] = rw_init
            end
        end
        domega2[k] = repeat(reshape(scales, d, 1), 1, d)
    end
    return domega2
end

function _saemixmh_build_blocks(levels::Vector{_SaemixMHLevel}, domega2)
    groups = Dict{Vector{Int}, Vector{Int}}()
    order = Vector{Int}[]
    for (k, lv) in enumerate(levels)
        # one entry cannot move alone on a simplex: these levels keep their own kernels
        lv.re_type in _SIMPLEX_RE_TYPES && continue
        g = get!(groups, lv.group_pos) do
            push!(order, Int[])
            last(order)
        end
        push!(g, k)
    end
    return map(filter(g -> length(g) > 1, order)) do g
        coords = [(k, d) for k in g for d in 1:(levels[k].dim)]
        scales = repeat([domega2[k][d, 1] for (k, d) in coords], 1, length(coords))
        _SaemixMHBlock(g, coords, scales, zeros(Int, size(scales)), zeros(length(g)))
    end
end

# number of `+` calls that have both random-effect terms as direct arguments
function _cs_count_term_pairs(ex, r1::Symbol, k1::Int, r2::Symbol, k2::Int)
    ex isa Expr || return 0
    args = ex.head === :call ? ex.args[2:end] : ex.args
    hit = ex.head === :call && ex.args[1] === :+ && count(a -> _cs_is_term(a, r1, k1), args) == 1 &&
        count(a -> _cs_is_term(a, r2, k2), args) == 1
    return hit + sum((_cs_count_term_pairs(a, r1, k1, r2, k2) for a in args); init = 0)
end

# Sums (r1, k1, r2, k2) of two normal random-effect terms of different grouping columns (component k,
# 0 for a scalar effect) whose every use in the model is as two direct arguments of one `+`.
function _saemixmh_sum_pairs(dm::DataModel, re_names::Vector{Symbol})
    model = get_model(dm)
    types, cols = get_re_types(get_random(model)), get_re_groups(get_random(model))
    pairs = Tuple{Symbol, Int, Symbol, Int}[]
    length(unique(getproperty(cols, re) for re in re_names)) > 1 || return pairs
    lines = Any[]
    append!(lines, get_formulas_ir(get_formulas(model)).lines)
    excluded = Set{Symbol}()
    de = model.de
    if de !== nothing
        de.prede !== nothing && append!(lines, de.prede.meta.lines)
        de.de !== nothing && union!(excluded, de.de.meta.var_syms, de.de.meta.fun_syms)
        de.initial !== nothing && union!(excluded, de.initial.ir.var_syms, de.initial.ir.prop_syms)
    end
    lines = map(_cs_normal_form, lines)
    count_all(f) = sum((f(l) for l in lines); init = 0)
    n_term(re, k) = count_all(l -> _cs_count_term(l, re, k))
    dims = get_laplace_cache(get_re_group_info(dm)).dims
    terms = Tuple{Symbol, Int}[]
    for (ri, re) in enumerate(re_names)
        type = get(types, re, :Unknown)
        re in excluded && continue
        if type === :Normal
            push!(terms, (re, 0))
        elseif type === :MvNormal && count_all(l -> _cs_count_sym(l, re)) == sum(k -> n_term(re, k), 1:dims[ri])
            append!(terms, [(re, k) for k in 1:dims[ri]])
        end
    end
    for (j, (r2, k2)) in enumerate(terms), (r1, k1) in terms[1:(j - 1)]
        getproperty(cols, r1) === getproperty(cols, r2) && continue
        n = count_all(l -> _cs_count_term_pairs(l, r1, k1, r2, k2))
        n >= 1 && n == n_term(r1, k1) == n_term(r2, k2) && push!(pairs, (r1, k1, r2, k2))
    end
    return pairs
end

# One shift per connected set of levels of two grouping columns: a site and its patients, or all persons
# and all items of a crossed design. Sums with a level held constant in the set are left out.
function _saemixmh_build_shifts(
        dm::DataModel, batch_info::REBatchInfo, levels::Vector{_SaemixMHLevel}, re_names::Vector{Symbol}
    )
    shifts = _SaemixMHShift[]
    ids = get_ind_level_ids(get_laplace_cache(get_re_group_info(dm)))
    cols = get_re_groups(get_random(get_model(dm)))
    inds = get_inds(batch_info)
    pairs = _saemixmh_sum_pairs(dm, re_names)
    colset(p) = Set((getproperty(cols, p[1]), getproperty(cols, p[3])))
    for cs in unique(map(colset, pairs))
        sums = filter(p -> colset(p) == cs, pairs)
        members = findall(lv -> any(p -> re_names[lv.ri] in (p[1], p[3]), sums), levels)
        parent = collect(eachindex(inds))
        root(p) = (
            while parent[p] != p
                p = parent[p]
            end; p
        )
        n_free = zeros(Int, length(inds), length(re_names))
        for k in members, q in levels[k].group_pos
            parent[root(q)] = root(first(levels[k].group_pos))
            n_free[q, levels[k].ri] += 1
        end
        roots = map(root, eachindex(inds))
        for s in unique(roots)
            isfree(re) = (r = findfirst(==(re), re_names); all(p -> roots[p] != s || n_free[p, r] == length(unique(ids[inds[p]][r])), eachindex(inds)))
            use = filter(p -> isfree(p[1]) && isfree(p[3]), sums)
            isempty(use) && continue
            sh = _SaemixMHShift(Int[], Vector{Tuple{Int, Int, Int}}[], length(use))
            for k in members
                roots[first(levels[k].group_pos)] == s || continue
                re = re_names[levels[k].ri]
                terms = Tuple{Int, Int, Int}[]
                for (j, (r1, k1, r2, k2)) in enumerate(use)
                    re === r1 && push!(terms, (max(k1, 1), j, 1))
                    re === r2 && push!(terms, (max(k2, 1), j, -1))
                end
                isempty(terms) || (push!(sh.levels, k); push!(sh.terms, terms))
            end
            push!(shifts, sh)
        end
    end
    return shifts
end

function _saemixmh_init_state(
        dm::DataModel,
        batch_info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        rng::AbstractRNG,
        re_names::Vector{Symbol},
        rw_init::Float64;
        b0 = nothing, learned::Bool = false, level_shift::Bool = true
    )
    nb = get_n_b(batch_info)
    n_inds = length(get_inds(batch_info))
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    levels = _saemixmh_build_levels(dm, batch_info, re_names)
    b = zeros(Float64, nb)
    b0 === nothing ? _saemixmh_init_b!(b, levels, dm, θ, const_cache, cache, rng, re_names) :
        copyto!(b, b0)
    b_ok = _em_vet_init_b(dm, batch_info, θ_re, b, const_cache, cache, rng, re_names, "SaemixMH")
    b_ok === b || copyto!(b, b_ok)
    indiv_ll = Vector{Float64}(undef, n_inds)
    _saemixmh_init_indiv_ll!(indiv_ll, dm, batch_info, θ_re, const_cache, cache, b)
    level_plp = Vector{Float64}(undef, length(levels))
    _saemixmh_level_plp!(level_plp, levels, dm, θ_re, const_cache, cache, b)
    domega2 = _saemixmh_init_domega2(levels, dm, θ, const_cache, cache, re_names, rw_init)
    # Scratch for multi-individual levels: sized to the largest level group so the
    # accept/reject step never allocates (was one Vector per proposal per step).
    max_group = isempty(levels) ? 0 : maximum(length(lv.group_pos) for lv in levels)
    blocks = _saemixmh_build_blocks(levels, domega2)
    in_block = falses(length(levels))
    foreach(blk -> in_block[blk.levels] .= true, blocks)
    return _SaemixMHState(
        b, similar(b), indiv_ll, level_plp, levels,
        domega2, [zeros(Int, size(m)) for m in domega2], Vector{Float64}(undef, max_group),
        blocks, in_block, level_shift ? _saemixmh_build_shifts(dm, batch_info, levels, re_names) : _SaemixMHShift[],
        0, 0, Float64[], Float64[], UInt(0), learned ? _saemixmh_build_learned(levels) : _SaemixMHLearned[], false
    )
end

# Syncs `indiv_ll` to θ outside an E-step. `θ_key` holds the values of `θ_re` and may be
# shared by the states of one pass.
function _saemixmh_sync_ll!(
        state::_SaemixMHState, dm::DataModel, batch_info::REBatchInfo, θ_re::ComponentArray,
        const_cache::REConstantsCache, cache::_LLCache, θ_key::Vector{Float64}
    )
    _saemixmh_init_indiv_ll!(state.indiv_ll, dm, batch_info, θ_re, const_cache, cache, state.b)
    state.ll_θ = θ_key
    state.ll_b = copyto!(resize!(state.ll_b, length(state.b)), state.b)
    state.ll_dm = objectid(dm)
    return state
end
function _saemixmh_ll_synced(state::_SaemixMHState, dm::DataModel, θ_re)
    (state.ll_dm == objectid(dm) && state.ll_b == state.b && length(state.ll_θ) == length(θ_re)) ||
        return false
    @inbounds for i in eachindex(state.ll_θ)
        state.ll_θ[i] == θ_re[i] || return false
    end
    return true
end

# ---------------------------------------------------------------------------
# Kernel 1: prior-proposal MH (likelihood-ratio acceptance)
# ---------------------------------------------------------------------------

function _saemixmh_kern1!(
        state::_SaemixMHState,
        dm::DataModel,
        batch_info::REBatchInfo,
        θ_re::ComponentArray,   # pre-symmetrized once per E-step by the caller
        const_cache::REConstantsCache,
        cache::_LLCache,
        rng::AbstractRNG,
        re_names::Vector{Symbol},
        n_steps::Int,
        anneal_sds::NamedTuple;
        xtab = nothing
    )
    n_steps == 0 && return
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = cache.model_funs
    helpers = cache.helpers
    has_anneal = !isempty(anneal_sds)
    b = state.b
    b_prop = state.b_prop
    indiv_ll = state.indiv_ll

    # Note: kernel 1 iterates step-outer / level-inner, so hoisting the (b-independent)
    # prior build out of the step loop would require materialising a per-level vector.
    # In the common case each batch holds a single level, where that allocation outweighs
    # the saved rebuild, so the build is left in place here (kernels 2 & 3, which are
    # level-outer, hoist it cheaply).
    for _ in 1:n_steps
        for (k, lv) in enumerate(state.levels)
            re = re_names[lv.ri]
            const_cov = get_const_cov(get_individuals(dm)[lv.rep_ind])
            dist = getproperty(dists_builder(θ_re, const_cov, _tab_mf(model_funs, xtab, lv.rep_ind), helpers), re)
            if has_anneal && haskey(anneal_sds, re)
                dist = _saem_apply_anneal_dist(dist, getfield(anneal_sds, re))
            end

            # Propose η* ~ prior (or annealed prior)
            eta_star = rand(rng, dist)

            # Build proposed b: copy current b, overwrite this level's range
            copyto!(b_prop, b)
            r = lv.range
            if lv.dim == 1
                b_prop[first(r)] = Float64(
                    eta_star isa AbstractVector ? eta_star[1] :
                        eta_star
                )
            else
                for j in 1:(lv.dim)
                    b_prop[r[j]] = Float64(
                        eta_star isa AbstractVector ? eta_star[j] :
                            eta_star
                    )
                end
            end

            # Accept / reject (likelihood ratio only — prior terms cancel)
            state.n_total += 1
            if length(lv.group_pos) == 1
                # Fast path: single individual — no temporary vector allocation
                pos = lv.group_pos[1]
                i = get_inds(batch_info)[pos]
                η_ind = _build_eta_ind(dm, i, batch_info, b_prop, const_cache, θ_re)
                ll_new = _loglikelihood_individual(dm, i, θ_re, η_ind, cache, _tab_rf(xtab, i))
                if log(rand(rng)) < ll_new - indiv_ll[pos]
                    copyto!(b, b_prop)
                    state.level_plp[k] = logpdf(dist, eta_star)
                    indiv_ll[pos] = ll_new
                    state.n_accept += 1
                end
            else
                Δ_ll = 0.0
                new_ll = state.ll_scratch   # filled 1:length(lv.group_pos) below
                for (gi, pos) in enumerate(lv.group_pos)
                    i = get_inds(batch_info)[pos]
                    η_ind = _build_eta_ind(dm, i, batch_info, b_prop, const_cache, θ_re)
                    ll_new = _loglikelihood_individual(dm, i, θ_re, η_ind, cache, _tab_rf(xtab, i))
                    new_ll[gi] = ll_new
                    Δ_ll += ll_new - indiv_ll[pos]
                end
                if log(rand(rng)) < Δ_ll
                    copyto!(b, b_prop)
                    state.level_plp[k] = logpdf(dist, eta_star)
                    for (gi, pos) in enumerate(lv.group_pos)
                        indiv_ll[pos] = new_ll[gi]
                    end
                    state.n_accept += 1
                end
            end
        end
    end
    return
end

# saemix's update of one RW scale of level k, with a gain that decreases in the number of
# adaptations of that scale. A constant gain makes the step depend on the recent path of the
# same chain, which biases the draws (#612).
function _saemixmh_adapt!(
        state::_SaemixMHState, k::Int, coord::Int, col::Int, accept_rate, proba_mcmc, stepsize_rw
    )
    return _saemixmh_adapt!(state.domega2[k], state.n_adapt[k], coord, col, accept_rate, proba_mcmc, stepsize_rw)
end
function _saemixmh_adapt!(
        domega2::Matrix{Float64}, n_adapt::Matrix{Int}, coord::Int, col::Int, accept_rate, proba_mcmc, stepsize_rw
    )
    j = n_adapt[coord, col] += 1
    gain = stepsize_rw * min(1.0, 20 / j)^0.7
    scale = domega2[coord, col] * (1.0 + gain * (accept_rate - proba_mcmc))
    domega2[coord, col] = max(scale, 1.0e-8)
    return
end

# Random-walk step of the coordinates `coords` of level `lv` in the bijected space, with the scales in
# column `col` of `domega2`. Writes the proposal to `b_prop` and returns its log-Jacobian correction.
# A simplex walks in its additive log-ratios, as none of its entries can move alone. The step of the last
# entry, their reference, shifts all of them: a rare last entry hardly moves by steps of single ratios.
function _saemixmh_walk!(
        b_prop::Vector{Float64}, b::Vector{Float64}, lv::_SaemixMHLevel, coords,
        domega2::Matrix{Float64}, col::Int, rng::AbstractRNG
    )
    r = lv.range
    if lv.re_type in _SIMPLEX_RE_TYPES
        z_curr = _amh_bij_forward(Val(:MvLogitNormal), view(b, r))
        z_prop = copy(z_curr)
        for d in coords
            δ = domega2[d, col] * randn(rng)
            d == lv.dim ? (z_prop .-= δ) : (z_prop[d] += δ)
        end
        b_prop[r] = _amh_bij_inverse(Val(:MvLogitNormal), z_prop)
        return _amh_bij_log_jac(Val(:MvLogitNormal), z_prop, z_curr)
    end
    log_jac = 0.0
    for d in coords
        z_curr_d = _amh_bij_forward(lv.re_type, b[r[d]])
        z_prop_d = z_curr_d + domega2[d, col] * randn(rng)
        b_prop[r[d]] = _amh_bij_inverse(lv.re_type, z_prop_d)
        log_jac += _amh_bij_log_jac(lv.re_type, z_prop_d, z_curr_d)
    end
    return log_jac
end

# ---------------------------------------------------------------------------
# Kernel 2: per-dimension adaptive random-walk MH (full log-joint acceptance)
# ---------------------------------------------------------------------------

function _saemixmh_kern2!(
        state::_SaemixMHState,
        dm::DataModel,
        batch_info::REBatchInfo,
        θ_re::ComponentArray,   # pre-symmetrized once per E-step by the caller
        const_cache::REConstantsCache,
        cache::_LLCache,
        rng::AbstractRNG,
        re_names::Vector{Symbol},
        n_steps::Int,
        proba_mcmc::Float64,
        stepsize_rw::Float64,
        anneal_sds::NamedTuple;
        xtab = nothing
    )
    n_steps == 0 && return
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = cache.model_funs
    helpers = cache.helpers
    has_anneal = !isempty(anneal_sds)
    b = state.b
    b_prop = state.b_prop
    indiv_ll = state.indiv_ll

    for (k, lv) in enumerate(state.levels)
        nbc2 = zeros(Int, lv.dim)
        nt2 = zeros(Int, lv.dim)
        domega2_k = state.domega2[k]
        # Hoist the prior distribution out of the step loop (constant in b across steps).
        re = re_names[lv.ri]
        const_cov = get_const_cov(get_individuals(dm)[lv.rep_ind])
        dist = getproperty(dists_builder(θ_re, const_cov, _tab_mf(model_funs, xtab, lv.rep_ind), helpers), re)
        if has_anneal && haskey(anneal_sds, re)
            dist = _saem_apply_anneal_dist(dist, getfield(anneal_sds, re))
        end
        for _ in 1:n_steps
            r = lv.range

            # Per-dimension coordinate-wise proposal (in bijected z-space)
            for d in 1:(lv.dim)
                copyto!(b_prop, b)
                log_jac_d = _saemixmh_walk!(b_prop, b, lv, d, domega2_k, 1, rng)

                # New prior lp for this level (using b_prop). Where it is not finite, the proposal is
                # rejected without the model, which need not be defined there.
                new_plp = if lv.is_scalar
                    _amh_logpdf(dist, b_prop[first(r)])
                else
                    _amh_logpdf(dist, view(b_prop, r))
                end

                # Full log-joint ratio; fast path avoids temporary vector allocation
                state.n_total += 1
                nt2[d] += 1
                if length(lv.group_pos) == 1
                    # Fast path: single individual
                    pos = lv.group_pos[1]
                    i = get_inds(batch_info)[pos]
                    η_ind = _build_eta_ind(dm, i, batch_info, b_prop, const_cache, θ_re)
                    ll_new = isfinite(new_plp) ? _loglikelihood_individual(dm, i, θ_re, η_ind, cache, _tab_rf(xtab, i)) : -Inf
                    Δ = new_plp - state.level_plp[k] + (ll_new - indiv_ll[pos]) + log_jac_d
                    if log(rand(rng)) < Δ
                        copyto!(b, b_prop)
                        state.level_plp[k] = new_plp
                        indiv_ll[pos] = ll_new
                        state.n_accept += 1
                        nbc2[d] += 1
                    end
                else
                    Δ_ll = 0.0
                    new_ll = state.ll_scratch   # filled 1:length(lv.group_pos) below
                    for (gi, pos) in enumerate(lv.group_pos)
                        i = get_inds(batch_info)[pos]
                        η_ind = _build_eta_ind(dm, i, batch_info, b_prop, const_cache, θ_re)
                        ll_new = isfinite(new_plp) ? _loglikelihood_individual(dm, i, θ_re, η_ind, cache, _tab_rf(xtab, i)) : -Inf
                        new_ll[gi] = ll_new
                        Δ_ll += ll_new - indiv_ll[pos]
                    end
                    Δ = new_plp - state.level_plp[k] + Δ_ll + log_jac_d
                    if log(rand(rng)) < Δ
                        copyto!(b, b_prop)
                        state.level_plp[k] = new_plp
                        for (gi, pos) in enumerate(lv.group_pos)
                            indiv_ll[pos] = new_ll[gi]
                        end
                        state.n_accept += 1
                        nbc2[d] += 1
                    end
                end
            end
        end
        for d in 1:(lv.dim)
            nt2[d] == 0 && continue
            accept_rate = nbc2[d] / nt2[d]
            _saemixmh_adapt!(state, k, d, 1, accept_rate, proba_mcmc, stepsize_rw)
        end
    end
    return
end

@inline function _saemixmh_nrs2(dim::Int, outer_iter::Int)
    dim == 1 && return 1
    return mod(outer_iter, dim - 1) + 2
end

function _saemixmh_kern3!(
        state::_SaemixMHState,
        dm::DataModel,
        batch_info::REBatchInfo,
        θ_re::ComponentArray,   # pre-symmetrized once per E-step by the caller
        const_cache::REConstantsCache,
        cache::_LLCache,
        rng::AbstractRNG,
        re_names::Vector{Symbol},
        n_steps::Int,
        outer_iter::Int,
        proba_mcmc::Float64,
        stepsize_rw::Float64,
        anneal_sds::NamedTuple;
        xtab = nothing
    )
    n_steps == 0 && return
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    model_funs = cache.model_funs
    helpers = cache.helpers
    has_anneal = !isempty(anneal_sds)
    b = state.b
    b_prop = state.b_prop
    indiv_ll = state.indiv_ll

    for (k, lv) in enumerate(state.levels)
        state.in_block[k] && continue   # moved by _saemixmh_kern3_block!
        d = lv.dim
        nrs2 = _saemixmh_nrs2(d, outer_iter)
        nbc2 = zeros(Int, d)
        nt2 = zeros(Int, d)
        VK = vcat(collect(1:d), collect(1:d))
        domega2_k = state.domega2[k]
        # Hoist the prior distribution out of the step loop (constant in b across steps).
        re = re_names[lv.ri]
        const_cov = get_const_cov(get_individuals(dm)[lv.rep_ind])
        dist = getproperty(dists_builder(θ_re, const_cov, _tab_mf(model_funs, xtab, lv.rep_ind), helpers), re)
        if has_anneal && haskey(anneal_sds, re)
            dist = _saem_apply_anneal_dist(dist, getfield(anneal_sds, re))
        end
        for _ in 1:n_steps
            r = lv.range
            if nrs2 < d
                vk = vcat(0, randperm(rng, d - 1)[1:(nrs2 - 1)])
                nb_iter2 = d
            else
                vk = collect(0:(d - 1))
                nb_iter2 = 1
            end
            for k2 in 1:nb_iter2
                vk2 = VK[k2 .+ vk]
                copyto!(b_prop, b)
                log_jac_block = _saemixmh_walk!(b_prop, b, lv, vk2, domega2_k, nrs2, rng)
                for coord in vk2
                    nt2[coord] += 1
                end

                new_plp = if lv.is_scalar
                    _amh_logpdf(dist, b_prop[first(r)])
                else
                    _amh_logpdf(dist, view(b_prop, r))
                end

                state.n_total += 1
                if length(lv.group_pos) == 1
                    pos = lv.group_pos[1]
                    i = get_inds(batch_info)[pos]
                    η_ind = _build_eta_ind(dm, i, batch_info, b_prop, const_cache, θ_re)
                    ll_new = isfinite(new_plp) ? _loglikelihood_individual(dm, i, θ_re, η_ind, cache, _tab_rf(xtab, i)) : -Inf
                    Δ = new_plp - state.level_plp[k] + (ll_new - indiv_ll[pos]) +
                        log_jac_block
                    if log(rand(rng)) < Δ
                        copyto!(b, b_prop)
                        state.level_plp[k] = new_plp
                        indiv_ll[pos] = ll_new
                        state.n_accept += 1
                        for coord in vk2
                            nbc2[coord] += 1
                        end
                    end
                else
                    Δ_ll = 0.0
                    new_ll = state.ll_scratch   # filled 1:length(lv.group_pos) below
                    for (gi, pos) in enumerate(lv.group_pos)
                        i = get_inds(batch_info)[pos]
                        η_ind = _build_eta_ind(dm, i, batch_info, b_prop, const_cache, θ_re)
                        ll_new = isfinite(new_plp) ? _loglikelihood_individual(dm, i, θ_re, η_ind, cache, _tab_rf(xtab, i)) : -Inf
                        new_ll[gi] = ll_new
                        Δ_ll += ll_new - indiv_ll[pos]
                    end
                    Δ = new_plp - state.level_plp[k] + Δ_ll + log_jac_block
                    if log(rand(rng)) < Δ
                        copyto!(b, b_prop)
                        state.level_plp[k] = new_plp
                        for (gi, pos) in enumerate(lv.group_pos)
                            indiv_ll[pos] = new_ll[gi]
                        end
                        state.n_accept += 1
                        for coord in vk2
                            nbc2[coord] += 1
                        end
                    end
                end
            end
        end
        for coord in 1:d
            nt2[coord] == 0 && continue
            accept_rate = nbc2[coord] / nt2[coord]
            _saemixmh_adapt!(state, k, coord, nrs2, accept_rate, proba_mcmc, stepsize_rw)
        end
    end
    return
end

# ---------------------------------------------------------------------------
# Kernels 1 and 3 over a block of levels (see _SaemixMHBlock)
# ---------------------------------------------------------------------------

# Priors of the levels of a block (annealed where `anneal_sds` says so).
function _saemixmh_block_dists(
        state::_SaemixMHState, blk::_SaemixMHBlock, dm::DataModel, θ_re::ComponentArray,
        cache::_LLCache, re_names::Vector{Symbol}, anneal_sds::NamedTuple; xtab = nothing
    )
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    return map(blk.levels) do k
        lv = state.levels[k]
        re = re_names[lv.ri]
        const_cov = get_const_cov(get_individuals(dm)[lv.rep_ind])
        dist = getproperty(dists_builder(θ_re, const_cov, _tab_mf(cache.model_funs, xtab, lv.rep_ind), cache.helpers), re)
        haskey(anneal_sds, re) ? _saem_apply_anneal_dist(dist, getfield(anneal_sds, re)) : dist
    end
end

# Accept or reject `state.b_prop`, which differs from `state.b` in levels of `blk` only. `Δ`
# holds every term of the log acceptance ratio but the outcome log-likelihoods; `blk.plp` the
# prior log-pdfs of the proposal.
function _saemixmh_block_accept!(
        state::_SaemixMHState, blk::_SaemixMHBlock, dm::DataModel, batch_info::REBatchInfo,
        θ_re::ComponentArray, const_cache::REConstantsCache, cache::_LLCache, rng::AbstractRNG,
        Δ::Float64; xtab = nothing
    )
    group_pos = state.levels[first(blk.levels)].group_pos
    new_ll = state.ll_scratch
    inside = all(isfinite, blk.plp)
    for (gi, pos) in enumerate(group_pos)
        i = get_inds(batch_info)[pos]
        η_ind = _build_eta_ind(dm, i, batch_info, state.b_prop, const_cache, θ_re)
        new_ll[gi] = inside ? _loglikelihood_individual(dm, i, θ_re, η_ind, cache, _tab_rf(xtab, i)) : -Inf
        Δ += new_ll[gi] - state.indiv_ll[pos]
    end
    state.n_total += 1
    log(rand(rng)) < Δ || return false
    copyto!(state.b, state.b_prop)
    for (j, k) in enumerate(blk.levels)
        state.level_plp[k] = blk.plp[j]
    end
    for (gi, pos) in enumerate(group_pos)
        state.indiv_ll[pos] = new_ll[gi]
    end
    state.n_accept += 1
    return true
end

# Kernel 1 for a block: all its levels are proposed from their priors at once.
function _saemixmh_kern1_block!(
        state::_SaemixMHState, dm::DataModel, batch_info::REBatchInfo, θ_re::ComponentArray,
        const_cache::REConstantsCache, cache::_LLCache, rng::AbstractRNG,
        re_names::Vector{Symbol}, n_steps::Int, anneal_sds::NamedTuple;
        xtab = nothing
    )
    n_steps == 0 && return
    b_prop = state.b_prop
    for blk in state.blocks
        dists = _saemixmh_block_dists(state, blk, dm, θ_re, cache, re_names, anneal_sds; xtab)
        for _ in 1:n_steps
            copyto!(b_prop, state.b)
            for (j, k) in enumerate(blk.levels)
                lv = state.levels[k]
                eta_star = rand(rng, dists[j])
                if eta_star isa AbstractVector
                    b_prop[lv.range] .= eta_star
                else
                    b_prop[first(lv.range)] = eta_star
                end
                blk.plp[j] = logpdf(dists[j], eta_star)
            end
            # the proposal is the prior, so only the likelihood ratio remains
            _saemixmh_block_accept!(state, blk, dm, batch_info, θ_re, const_cache, cache, rng, 0.0; xtab)
        end
    end
    return
end

# Kernel 3 for a block: saemix's block random walk over all entries of its levels.
function _saemixmh_kern3_block!(
        state::_SaemixMHState, dm::DataModel, batch_info::REBatchInfo, θ_re::ComponentArray,
        const_cache::REConstantsCache, cache::_LLCache, rng::AbstractRNG,
        re_names::Vector{Symbol}, n_steps::Int, outer_iter::Int, proba_mcmc::Float64,
        stepsize_rw::Float64, anneal_sds::NamedTuple;
        xtab = nothing
    )
    n_steps == 0 && return
    b = state.b
    b_prop = state.b_prop
    for blk in state.blocks
        D = length(blk.coords)
        nrs2 = _saemixmh_nrs2(D, outer_iter)
        dists = _saemixmh_block_dists(state, blk, dm, θ_re, cache, re_names, anneal_sds; xtab)
        nbc2 = zeros(Int, D)
        nt2 = zeros(Int, D)
        VK = vcat(collect(1:D), collect(1:D))
        for _ in 1:n_steps
            if nrs2 < D
                vk = vcat(0, randperm(rng, D - 1)[1:(nrs2 - 1)])
                nb_iter2 = D
            else
                vk = collect(0:(D - 1))
                nb_iter2 = 1
            end
            for k2 in 1:nb_iter2
                vk2 = VK[k2 .+ vk]
                copyto!(b_prop, b)
                Δ = 0.0
                for c in vk2
                    k, d = blk.coords[c]
                    lv = state.levels[k]
                    z_curr = _amh_bij_forward(lv.re_type, b[lv.range[d]])
                    z_prop = z_curr + blk.domega2[c, nrs2] * randn(rng)
                    b_prop[lv.range[d]] = _amh_bij_inverse(lv.re_type, z_prop)
                    Δ += _amh_bij_log_jac(lv.re_type, z_prop, z_curr)
                    nt2[c] += 1
                end
                for (j, k) in enumerate(blk.levels)
                    lv = state.levels[k]
                    blk.plp[j] = lv.is_scalar ? _amh_logpdf(dists[j], b_prop[first(lv.range)]) :
                        _amh_logpdf(dists[j], view(b_prop, lv.range))
                    Δ += blk.plp[j] - state.level_plp[k]
                end
                if _saemixmh_block_accept!(state, blk, dm, batch_info, θ_re, const_cache, cache, rng, Δ; xtab)
                    for c in vk2
                        nbc2[c] += 1
                    end
                end
            end
        end
        for c in 1:D
            nt2[c] == 0 && continue
            _saemixmh_adapt!(blk.domega2, blk.n_adapt, c, nrs2, nbc2[c] / nt2[c], proba_mcmc, stepsize_rw)
        end
    end
    return
end

# ---------------------------------------------------------------------------
# Independence proposals learned from the chain
# ---------------------------------------------------------------------------

const _SAEMIXMH_LEARN_FROM = 7      # first iteration after the burn-in of SAEM
const _SAEMIXMH_LEARN_USE = 50      # kernel 3 runs until here
const _SAEMIXMH_LEARN_UNTIL = 306   # shortcut: fixed to the default schedule of SAEM (maxiters = 600)
const _SAEMIXMH_LEARN_MAX_DIM = 20
const _SAEMIXMH_LEARN_MIN_ACCEPT = 0.2    # below, kernel 3 stays (network weights)

# Plain loops for the small matrices of one block: BLAS calls from many threads wait for each other.
# Lower Cholesky factor in place; false when A is not positive definite.
function _small_chol!(A::Matrix{Float64})
    n = size(A, 1)
    @inbounds for j in 1:n
        s = A[j, j]
        for k in 1:(j - 1)
            s -= A[j, k]^2
        end
        (s > 0 && isfinite(s)) || return false
        A[j, j] = d = sqrt(s)
        for i in (j + 1):n
            t = A[i, j]
            for k in 1:(j - 1)
                t -= A[i, k] * A[j, k]
            end
            A[i, j] = t / d
        end
    end
    return true
end
function _small_fsub!(L::Matrix{Float64}, x::AbstractVector{Float64})    # x <- L \ x
    n = size(L, 1)
    @inbounds for i in 1:n
        s = x[i]
        for k in 1:(i - 1)
            s -= L[i, k] * x[k]
        end
        x[i] = s / L[i, i]
    end
    return x
end
function _small_bsub!(L::Matrix{Float64}, x::AbstractVector{Float64})    # x <- L' \ x
    n = size(L, 1)
    @inbounds for i in n:-1:1
        s = x[i]
        for k in (i + 1):n
            s -= L[k, i] * x[k]
        end
        x[i] = s / L[i, i]
    end
    return x
end
# |L \ (x - c)|^2 and |L' (x - c)|^2, `w` is workspace
function _small_quad_inv(L::Matrix{Float64}, x, c, w)
    @inbounds for i in eachindex(w)
        w[i] = x[i] - c[i]
    end
    return sum(abs2, _small_fsub!(L, w))
end
function _small_quad(L::Matrix{Float64}, x, c)
    n = size(L, 1); q = 0.0
    @inbounds for j in 1:n
        s = 0.0
        for i in j:n
            s += L[i, j] * (x[i] - c[i])
        end
        q += s^2
    end
    return q
end
_small_logdet(L::Matrix{Float64}) = sum(i -> log(L[i, i]), axes(L, 1))

# Vectors of normal-type random effects (two or more entries): all effects of the batch when one of them
# is common to all its individuals (one individual, or a nested design) and they are few, else those that
# belong to the same individuals. The first level of a block has all individuals of the block.
function _saemixmh_build_learned(levels::Vector{_SaemixMHLevel})
    ok(lv) = lv.re_type in (:Normal, :LogNormal, :MvNormal, :MvLogNormal)
    groups = Vector{Int}[]
    if all(ok, levels) && sum(lv -> lv.dim, levels; init = 0) <= _SAEMIXMH_LEARN_MAX_DIM
        n = length(union(Int[], (lv.group_pos for lv in levels)...))
        top = findfirst(lv -> length(lv.group_pos) == n, levels)
        top === nothing || push!(groups, vcat(top, setdiff(eachindex(levels), top)))
    end
    if isempty(groups)
        same = Dict{Vector{Int}, Vector{Int}}()
        for (k, lv) in enumerate(levels)
            ok(lv) && push!(get!(same, lv.group_pos, Int[]), k)
        end
        append!(groups, sort!(collect(values(same))))
    end
    out = _SaemixMHLearned[]
    for g in groups
        coords = [(k, d) for k in g for d in 1:(levels[k].dim)]
        D = length(coords)
        1 < D <= _SAEMIXMH_LEARN_MAX_DIM || continue
        blk = _SaemixMHBlock(g, coords, zeros(D, 0), zeros(Int, D, 0), zeros(length(g)))
        v() = zeros(D)
        M() = zeros(D, D)
        push!(out, _SaemixMHLearned(blk, 0, v(), M(), v(), M(), 0, M(), v(), 0.5, v(), M(), M(), M(), v(), v(), v(), v()))
    end
    return out
end

_saemixmh_islog(lv::_SaemixMHLevel) = lv.re_type === :LogNormal || lv.re_type === :MvLogNormal

# Prior mean and covariance of a block on the scale of the normal.
function _saemixmh_prior_moments!(μ, Ω, blk::_SaemixMHBlock, levels, dists)
    fill!(Ω, 0.0)
    o = 0
    for (j, k) in enumerate(blk.levels)
        lv, dist = levels[k], dists[j]
        if lv.is_scalar
            μ[o + 1] = lv.re_type === :LogNormal ? dist.μ : mean(dist)
            Ω[o + 1, o + 1] = lv.re_type === :LogNormal ? dist.σ^2 : var(dist)
        else
            r = (o + 1):(o + lv.dim)
            nd = lv.re_type === :MvLogNormal ? dist.normal : dist
            μ[r] .= mean(nd)
            Ω[r, r] .= cov(nd)
        end
        o += lv.dim
    end
    return nothing
end

function _saemixmh_learn!(l::_SaemixMHLearned)
    l.t += 1
    g = 2 / (l.t + 1)
    w = l.w
    D = length(w)
    @inbounds for i in 1:D
        w[i] = l.z[i] - l.m[i]
        l.m[i] += g * w[i]
        l.μ0[i] += g * (l.μ[i] - l.μ0[i])
    end
    @inbounds for j in 1:D, i in 1:D
        l.S[i, j] = (1 - g) * (l.S[i, j] + g * w[i] * w[j])
        l.Ω0[i, j] += g * (l.Ω[i, j] - l.Ω0[i, j])
    end
    return nothing
end

# Likelihood part of the learned moments: their precision minus that of the prior in force while
# they were learned. Renewed when the chain has 10 % more draws, fixed once learning ends.
function _saemixmh_learned_refresh!(l::_SaemixMHLearned)
    l.tP > 0 && l.t - l.tP <= l.t ÷ 10 && return true
    D = length(l.m)
    F0 = cholesky(Symmetric(l.Ω0); check = false)
    FS = cholesky(Symmetric(l.S + Diagonal(diag(l.Ω0)) * (0.05 * (D + 2) / (l.t + D + 2))); check = false)
    issuccess(F0) && issuccess(FS) || return false
    R = Matrix(F0.L)
    # in units of the prior; negative directions carry no information
    e = eigen(Symmetric(R' * (FS \ R) - I))
    keep = e.values .> 1.0e-8
    W = R' \ e.vectors[:, keep]
    l.P .= W * Diagonal(e.values[keep]) * W'
    l.h .= W * (e.vectors[:, keep]' * (R' * (FS \ l.m) - F0.L \ l.μ0))
    l.tP = l.t
    return true
end

# Centre `c` and lower factor `K` of the precision of the proposal at the prior moments in force.
function _saemixmh_learned_proposal!(l::_SaemixMHLearned)
    _saemixmh_learned_refresh!(l) || return false
    D = length(l.m)
    fill!(l.K, 0.0)
    @inbounds for j in 1:D          # inverse of the prior covariance, column by column
        c = view(l.K, :, j)
        c[j] = 1.0
        _small_bsub!(l.L0, _small_fsub!(l.L0, c))
    end
    @inbounds for i in 1:D
        s = l.h[i]
        for j in 1:D
            s += l.K[i, j] * l.μ[j]
        end
        l.c[i] = s
    end
    l.K .+= l.P
    _small_chol!(l.K) || return false
    _small_bsub!(l.K, _small_fsub!(l.K, l.c))
    return true
end

# Independence proposals 0.9 N(c, 1.44 inv(K K')) + 0.1 prior for every learned block. True when every
# random effect of the batch is in a block that had them and accepts them often enough.
function _saemixmh_kern_learned!(
        state::_SaemixMHState, dm::DataModel, batch_info::REBatchInfo, θ_re::ComponentArray,
        const_cache::REConstantsCache, cache::_LLCache, rng::AbstractRNG,
        re_names::Vector{Symbol}, n_steps::Int, outer_iter::Int, anneal_sds::NamedTuple;
        xtab = nothing
    )
    b, b_prop = state.b, state.b_prop
    all_used = sum(l -> length(l.blk.levels), state.learned; init = 0) == length(state.levels)
    for l in state.learned
        blk = l.blk
        dists = _saemixmh_block_dists(state, blk, dm, θ_re, cache, re_names, anneal_sds; xtab)
        _saemixmh_prior_moments!(l.μ, l.Ω, blk, state.levels, dists)
        copyto!(l.L0, l.Ω)
        if !_small_chol!(l.L0)
            all_used = false
            continue
        end
        entry(k, d) = state.levels[k].range[d]
        z, x = l.z, l.x
        for (i, (k, d)) in enumerate(blk.coords)
            z[i] = _saemixmh_islog(state.levels[k]) ? log(b[entry(k, d)]) : b[entry(k, d)]
        end
        if outer_iter > _SAEMIXMH_LEARN_USE && l.t > 0 && _saemixmh_learned_proposal!(l)
            # log densities up to the same constant
            ld0, ld1 = _small_logdet(l.L0), _small_logdet(l.K) - length(z) * log(1.2)
            lprior(x) = -0.5 * _small_quad_inv(l.L0, x, l.μ, l.w) - ld0
            function lq(x, lp)
                a = log(0.9) - 0.5 * _small_quad(l.K, x, l.c) / 1.44 + ld1
                p = log(0.1) + lp
                return max(a, p) + log1p(exp(-abs(a - p)))
            end
            lp = lprior(z)
            n_acc = 0
            for _ in 1:n_steps
                from_prior = rand(rng) < 0.1
                randn!(rng, x)
                if from_prior
                    for i in length(x):-1:1
                        x[i] = l.μ[i] + sum(k -> l.L0[i, k] * x[k], 1:i)
                    end
                else
                    _small_bsub!(l.K, x)
                    x .= l.c .+ 1.2 .* x
                end
                copyto!(b_prop, b)
                for (i, (k, d)) in enumerate(blk.coords)
                    b_prop[entry(k, d)] = _saemixmh_islog(state.levels[k]) ? exp(x[i]) : x[i]
                end
                for (j, k) in enumerate(blk.levels)
                    lv = state.levels[k]
                    blk.plp[j] = lv.is_scalar ? logpdf(dists[j], b_prop[first(lv.range)]) :
                        logpdf(dists[j], view(b_prop, lv.range))
                end
                lp_x = lprior(x)
                Δ = (lp_x - lq(x, lp_x)) - (lp - lq(z, lp))
                if _saemixmh_block_accept!(state, blk, dm, batch_info, θ_re, const_cache, cache, rng, Δ; xtab)
                    copyto!(z, x)
                    lp = lp_x
                    n_acc += 1
                end
            end
            outer_iter <= _SAEMIXMH_LEARN_UNTIL && (l.rate += 0.1 * (n_acc / n_steps - l.rate))
            all_used &= l.rate >= _SAEMIXMH_LEARN_MIN_ACCEPT
        else
            all_used = false
        end
        _SAEMIXMH_LEARN_FROM <= outer_iter <= _SAEMIXMH_LEARN_UNTIL && _saemixmh_learn!(l)
    end
    return all_used
end

# Shift of two grouping levels against each other, drawn from its exact conditional: with the sums fixed the
# density of d is the product of the normal priors at b_k + S_k d (S_k: the signs in `terms`), so d is normal
# with precision P = Σ S_k' Λ_k S_k and mean P \ Σ S_k' Λ_k (μ_k - b_k). No likelihood call, always accepted.
function _saemixmh_shift!(
        state::_SaemixMHState, dm::DataModel, θ_re::ComponentArray, cache::_LLCache,
        rng::AbstractRNG, re_names::Vector{Symbol}, anneal_sds::NamedTuple; xtab = nothing
    )
    isempty(state.shifts) && return
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    function prior(k)
        lv = state.levels[k]
        re = re_names[lv.ri]
        const_cov = get_const_cov(get_individuals(dm)[lv.rep_ind])
        dist = getproperty(dists_builder(θ_re, const_cov, _tab_mf(cache.model_funs, xtab, lv.rep_ind), cache.helpers), re)
        return haskey(anneal_sds, re) ? _saem_apply_anneal_dist(dist, getfield(anneal_sds, re)) : dist
    end
    for sh in state.shifts
        P, h = zeros(sh.n_sums, sh.n_sums), zeros(sh.n_sums)
        dists = map(prior, sh.levels)
        for (k, terms, dist) in zip(sh.levels, sh.terms, dists)
            b = view(state.b, state.levels[k].range)
            Λ = dist isa Normal ? 1 / var(dist) : invcov(dist)
            r = dist isa Normal ? Λ * (mean(dist) - b[1]) : Λ * (mean(dist) .- b)
            for (c, j, s) in terms
                h[j] += s * r[c]
                for (c2, j2, s2) in terms
                    P[j, j2] += s * s2 * Λ[c, c2]
                end
            end
        end
        C = cholesky!(Symmetric(P); check = false)
        issuccess(C) || continue
        d = C \ h + C.U \ randn(rng, sh.n_sums)
        all(isfinite, d) || continue
        for (k, terms, dist) in zip(sh.levels, sh.terms, dists)
            lv = state.levels[k]
            b = view(state.b, lv.range)
            for (c, j, s) in terms
                b[c] += s * d[j]
            end
            state.level_plp[k] = logpdf(dist, lv.is_scalar ? b[1] : b)
        end
    end
    return
end

# One sweep: kernels 1, 2 and 3 (or the learned proposals) in turn, then the shift between levels.
function _saemixmh_sweep!(
        state, dm::DataModel, info::REBatchInfo, θ_re, const_cache::REConstantsCache,
        cache::_LLCache, rng::AbstractRNG, re_names::Vector{Symbol}, sampler::SaemixMH,
        outer_iter::Int, anneal_sds::NamedTuple; xtab = nothing
    )
    _saemixmh_kern1!(
        state, dm, info, θ_re, const_cache, cache, rng, re_names,
        sampler.n_kern1, anneal_sds; xtab
    )
    _saemixmh_kern1_block!(
        state, dm, info, θ_re, const_cache, cache, rng, re_names,
        sampler.n_kern1, anneal_sds; xtab
    )
    _saemixmh_kern2!(
        state, dm, info, θ_re, const_cache, cache, rng, re_names,
        sampler.n_kern2, sampler.proba_mcmc, sampler.stepsize_rw,
        anneal_sds; xtab
    )
    # kernel 3 stays until every random effect has learned proposals
    learned = sampler.n_learned > 0 && _saemixmh_kern_learned!(
        state, dm, info, θ_re, const_cache, cache, rng, re_names,
        sampler.n_learned, outer_iter, anneal_sds; xtab
    )
    state.all_learned = learned
    if !learned
        _saemixmh_kern3!(
            state, dm, info, θ_re, const_cache, cache, rng, re_names,
            sampler.n_kern3, outer_iter, sampler.proba_mcmc,
            sampler.stepsize_rw, anneal_sds; xtab
        )
        _saemixmh_kern3_block!(
            state, dm, info, θ_re, const_cache, cache, rng, re_names,
            sampler.n_kern3, outer_iter, sampler.proba_mcmc,
            sampler.stepsize_rw, anneal_sds; xtab
        )
    end
    _saemixmh_shift!(state, dm, θ_re, cache, rng, re_names, anneal_sds; xtab)
    return nothing
end

# ---------------------------------------------------------------------------
# _mcem_sample_batch dispatch
# ---------------------------------------------------------------------------

function _mcem_sample_batch(
        dm::DataModel,
        info::REBatchInfo,
        θ::ComponentArray,
        const_cache::REConstantsCache,
        cache::_LLCache,
        sampler::SaemixMH,
        turing_kwargs,
        rng::AbstractRNG,
        re_names::Vector{Symbol},
        warm_start,
        last_params;
        anneal_sds::NamedTuple = NamedTuple(),
        outer_iter::Int = 1,
        xtab = nothing   # `_refree_table` at θ (#406)
    )
    nb = get_n_b(info)
    if nb == 0
        return (zeros(eltype(θ), 0, 0), nothing, eltype(θ)[])
    end

    # θ is constant across the whole E-step, so symmetrize the PSD blocks ONCE here
    # and thread the result through the resync helpers and the per-sweep kernels
    # (each used to recompute it; for PSD-Ω models that was a flat θ copy per call).
    θ_re = _symmetrize_psd_params(θ, get_fixed(get_model(dm)))
    xt = xtab !== nothing && xtab.T === eltype(θ_re) ? xtab : nothing

    # Initialize or warm-start state. `restart`: an existing chain is replaced by a new one.
    restart = !warm_start && last_params isa _SaemixMHState
    state = if warm_start && last_params isa _SaemixMHState
        last_params
    else
        # A flat b (the `re_0` seed of `fit_model`) is the chain's start; else a prior draw.
        _saemixmh_init_state(
            dm, info, θ, const_cache, cache, rng, re_names, sampler.rw_init;
            b0 = last_params isa AbstractVector{<:Real} ? last_params : nothing,
            learned = sampler.n_learned > 0, level_shift = sampler.level_shift
        )
    end

    # Re-sync indiv_ll and level_plp when θ has changed (e.g. M-step update), unless the
    # caller already synced indiv_ll to this θ and b.
    _saemixmh_ll_synced(state, dm, θ_re) ||
        _saemixmh_init_indiv_ll!(state.indiv_ll, dm, info, θ_re, const_cache, cache, state.b, xt)
    state.ll_dm = UInt(0)   # a sync holds for one E-step
    _saemixmh_level_plp!(
        state.level_plp, state.levels, dm, θ_re, const_cache, cache,
        state.b; anneal_sds = anneal_sds, xtab = xt
    )

    # A restarted chain starts at a prior draw: discard a burn-in before recording (#530).
    if restart
        for _ in 1:(sampler.cold_start_sweeps)
            _saemixmh_sweep!(
                state, dm, info, θ_re, const_cache, cache, rng, re_names, sampler,
                outer_iter, anneal_sds; xtab = xt
            )
        end
    end
    # Run n_samples sweeps (kernels 1-3 each). Every sweep is recorded as a column: SAEM
    # only consumes the last one, but MCEM averages the whole set to form Q.
    n_sweeps = max(1, get(turing_kwargs, :n_samples, 1))
    samples = similar(state.b, nb, n_sweeps)
    for s in 1:n_sweeps
        _saemixmh_sweep!(
            state, dm, info, θ_re, const_cache, cache, rng, re_names, sampler,
            outer_iter, anneal_sds; xtab = xt
        )
        @views samples[:, s] .= state.b
    end

    b_out = samples[:, end]
    return (samples, state, b_out)
end
