# Rebuild a DynamicPPL model with its evaluator wrapped in `invokelatest`, so models
# generated via runtime `eval` (world-age ahead of the caller) can be sampled. The
# [4]/[8] type-parameter positions are DynamicPPL.Model's `missings`/`threaded`
# parameters — centralized here (also used by VI) so a DynamicPPL bump is a
# one-line fix.
function _invokelatest_model(model)
    f_old = model.f
    f_wrap = (fargs...) -> Base.invokelatest(f_old, fargs...)
    miss = typeof(model).parameters[4]
    threaded = typeof(model).parameters[8]
    return DynamicPPL.Model{threaded, miss}(
        f_wrap, model.args, model.defaults, model.context
    )
end

const _MCMC_MODEL_CACHE = Dict{Tuple{Tuple{Vararg{Symbol}}, Tuple{Vararg{Symbol}}}, Symbol}()
const _MCMC_MODEL_CACHE_RE = Dict{
    Tuple{Tuple{Vararg{Symbol}}, Tuple{Vararg{Symbol}}, Tuple{Vararg{Symbol}}}, Symbol,
}()
# Guards both caches; held across the `Core.eval` so each key is defined once.
const _MCMC_MODEL_CACHE_LOCK = ReentrantLock()

# Likelihood of the model with random effects and its gradient at the last point. ForwardDiff
# differentiates the Turing model in ⌈D/12⌉ passes over one point (D = all sampled coordinates),
# and each pass would evaluate every individual, so a gradient cost O(N²). An individual depends
# on θ and its own η only: its gradient is taken once and every pass reads its derivatives from
# it. Like the likelihood cache, one per chain (Turing copies the model for parallel chains).
mutable struct _MCMCLikelihood{C}
    cache::C
    free::Vector{Int}      # positions of the sampled entries of θ
    θ::Vector{Float64}
    η::Vector{Vector{Float64}}
    ll::Float64
    gθ::Vector{Float64}
    gη::Vector{Vector{Float64}}
end
_MCMCLikelihood(cache, free) =
    _MCMCLikelihood(cache, free, Float64[], Vector{Float64}[], NaN, Float64[], Vector{Float64}[])

function _mcmc_loglikelihood(m::_MCMCLikelihood, dm, θ, η_vec, serialization)
    D = mapreduce(eltype, promote_type, η_vec; init = eltype(θ))
    D <: ForwardDiff.Dual{<:Any, Float64} ||
        return NoLimits.loglikelihood(dm, θ, η_vec; cache = m.cache, serialization = serialization)
    θv = ForwardDiff.value.(ComponentArrays.getdata(θ))
    ηv = [Vector{Float64}(ForwardDiff.value.(ComponentArrays.getdata(η))) for η in η_vec]
    (θv == m.θ && ηv == m.η) ||
        _mcmc_gradient!(m, dm, θv, getaxes(θ), ηv, map(getaxes, η_vec), serialization)
    return _mcmc_directional(D, m, ComponentArrays.getdata(θ), η_vec)
end

function _mcmc_gradient!(m, dm, θv, axθ, ηv, axs, serialization)
    p, N = length(m.free), length(ηv)
    θ0, fe = ComponentArray(θv, axθ), get_fixed(get_model(dm))
    lls = zeros(N)
    gs = Vector{Vector{Float64}}(undef, N)
    caches = m.cache isa Vector ? m.cache : [m.cache]
    function one!(i, c)
        x = vcat(θv[m.free], ηv[i])
        gs[i] = zeros(length(x))
        iszero(NoLimits._ind_weight(dm, i)) && return nothing
        f = z -> begin
            # Σ[i, j] and Σ[j, i] carry different partials, which `cholesky` takes for asymmetry
            θ = _symmetrize_psd_params(NoLimits._theta_with(θ0, m.free, view(z, 1:p)), fe)
            ll = NoLimits._loglikelihood_individual(dm, i, θ, ComponentArray(z[(p + 1):end], axs[i]), caches[c])
            return NoLimits._ind_weighted(dm, i, ll)
        end
        res = ForwardDiff.DiffResults.GradientResult(x)
        # one pass, and so one ODE solve, up to 16 derivatives (ForwardDiff's default ends at 12)
        ForwardDiff.gradient!(res, f, x, ForwardDiff.GradientConfig(f, x, NoLimits._hess_chunk(length(x), 16)))
        lls[i] = ForwardDiff.DiffResults.value(res)
        gs[i] = ForwardDiff.DiffResults.gradient(res)
        return nothing
    end
    if serialization isa EnsembleThreads && length(caches) > 1
        NoLimits._greedy_foreach(one!, N, length(caches))
    else
        foreach(i -> one!(i, 1), 1:N)
    end
    m.ll = sum(lls)
    m.gθ = sum(g -> g[1:p], gs)
    m.gη = [g[(p + 1):end] for g in gs]
    m.θ, m.η = θv, ηv
    return nothing
end

# The stored value with the derivatives along the partials of (θ, η).
function _mcmc_directional(::Type{D}, m, θ, η_vec) where {T, K, D <: ForwardDiff.Dual{T, Float64, K}}
    isfinite(m.ll) || return D(-Inf)
    ∂ = zero(ForwardDiff.Partials{K, Float64})
    for (g, x) in zip(m.gθ, view(θ, m.free))
        ∂ += g * ForwardDiff.partials(convert(D, x))
    end
    for (gi, η) in zip(m.gη, η_vec), (g, x) in zip(gi, ComponentArrays.getdata(η))
        ∂ += g * ForwardDiff.partials(convert(D, x))
    end
    return D(m.ll, ∂)
end

struct _MCMCReMeta{L, R}
    levels::L
    reps::R
    dim::Int
    is_scalar::Bool
end

# Refines the `:other` fallback NoLimits defines for samplers it cannot name.
@inline NoLimits._mcmc_sampler_kind(::NUTS) = :nuts
@inline NoLimits._mcmc_sampler_kind(::HMC) = :hmc
@inline NoLimits._mcmc_sampler_kind(::MH) = :mh

# Samplers that receive `nadapts = n_adapt`: NUTS only. HMCDA adapts too but keeps its own
# count; `_mcmc_warmup_rows` records its adaptation rows (#335, #468, #559).
@inline _mcmc_is_adaptive(sampler) = NoLimits._mcmc_sampler_kind(sampler) === :nuts

# Whether `sampler` moves parameter `n` in the unconstrained (linked) space. `MH()` and the
# other samplers that fall through to `false` can start on a closed edge of the support.
_mcmc_samples_linked(sampler, n::Symbol) = false
_mcmc_samples_linked(::Turing.Inference.Hamiltonian, n::Symbol) = true
_mcmc_samples_linked(::Turing.Inference.ExternalSampler{true}, n::Symbol) = true
_mcmc_samples_linked(s::Turing.Inference.RepeatSampler, n::Symbol) = _mcmc_samples_linked(s.sampler, n)
_mcmc_samples_linked(s::Gibbs, n::Symbol) = any(zip(s.varnames, s.samplers)) do (vns, spl)
    any(vn -> DynamicPPL.AbstractPPL.getsym(vn) === n, vns) && _mcmc_samples_linked(spl, n)
end

# A start on a closed edge of the prior support passes `insupport`, but its linked value is
# infinite and Turing fails without naming the parameter (#605).
function _mcmc_check_start_edge(n::Symbol, v, pr, sampler)
    _mcmc_samples_linked(sampler, n) || return nothing
    d = NoLimits._mcmc_sampling_dist(pr)
    z = try
        Bijectors.link(d, NoLimits._mcmc_sampling_value(pr, v))
    catch err
        err isa InterruptException && rethrow()
        return nothing  # no link to check; Turing decides
    end
    all(isfinite, z) && return nothing
    where_ = if v isa Number && d isa UnivariateDistribution
        lo, hi = extrema(d)
        side, b = abs(v - lo) <= abs(v - hi) ? ("lower", lo) : ("upper", hi)
        "$(n) = $(v) lies $(v == b ? "on" : "within rounding of") the $(side) bound $(b)"
    elseif v isa AbstractVector && z isa AbstractVector && length(z) == length(v)
        join(("$(n)[$(i)] = $(v[i])" for i in eachindex(v, z) if !isfinite(z[i])), ", ") *
            " lies on a bound"
    else
        "$(n) = $(v) lies on the edge"
    end
    throw(
        ArgumentError(
            "MCMC: theta_0_untransformed.$(where_) of the support of its prior $(pr). " *
                "$(nameof(typeof(sampler))) samples in an unconstrained space, where this " *
                "start is infinite. Pass a start strictly inside the support."
        )
    )
end

# Adaptation iterations Turing runs and how many of them stay in the returned chain as rows.
# Mirrors Turing's adaptive Hamiltonian `sample`: `nadapts = -1` (convenience constructors)
# means min(1000, N ÷ 2), `discard_initial = -1` means unset, `initial_state` turns adaptation
# off, and a sampler built with `n_adapts = 0` never adapts. Row k of the chain is iteration
# discard_initial + (k - 1) * thinning, and iterations below nadapts count as warm-up (#559).
function _mcmc_warmup_rows(sampler, turing_kwargs, n_adapt::Integer, n_samples::Integer)
    sampler isa Union{NUTS, HMCDA} || return (requested = 0, rows = 0)
    get(turing_kwargs, :initial_state, nothing) === nothing || return (requested = 0, rows = 0)
    nadapts = Int(get(turing_kwargs, :nadapts, _mcmc_is_adaptive(sampler) ? n_adapt : sampler.n_adapts))
    nadapts == -1 && (nadapts = min(1000, n_samples ÷ 2))
    discard = Int(get(turing_kwargs, :discard_initial, -1))
    discard == -1 && (discard = get(turing_kwargs, :discard_adapt, true) ? nadapts : 0)
    n_iter = iszero(sampler.n_adapts) ? 0 : nadapts
    thinning = Int(get(turing_kwargs, :thinning, 1))
    return (requested = nadapts, rows = cld(max(n_iter - discard, 0), thinning))
end

@inline function _mcmc_sampler_defaults(sampler)
    kind = NoLimits._mcmc_sampler_kind(sampler)
    if kind == :mh
        return (n_samples = 2500, n_adapt = 0)
    elseif kind == :hmc
        return (n_samples = 1500, n_adapt = 0)
    elseif kind == :nuts
        return (n_samples = 1000, n_adapt = 500)
    else
        return (n_samples = 1000, n_adapt = 0)
    end
end

# Shared θ-reconstruction metaprogramming for both MCMC model builders: sample the
# free fixed effects from their priors, merge with the constants, and rebuild the
# full fixed-effect ComponentArray in declaration order. priors/constants are the
# gensym'd model arguments, so a parameter with the same name cannot shadow them (#467).
# Structured RealLiePSDMatrix blocks are sampled on their free coordinates; the hooks
# `_mcmc_sampling_dist`, `_mcmc_prior_corrections` and `_mcmc_natural_value` are the
# identity / zero for every other prior.
function _mcmc_theta_reconstruction(
        fixed_names::Vector{Symbol}, free_names::Vector{Symbol}, priors::Symbol,
        constants::Symbol
    )
    assigns = Any[
        :($(n) ~ NoLimits._mcmc_sampling_dist(getfield($priors, $(QuoteNode(n)))))
            for n in free_names
    ]
    push!(
        assigns,
        :(Turing.@addlogprob! NoLimits._mcmc_prior_corrections($priors, $(Expr(:tuple, free_names...))))
    )
    free_nt = Expr(
        :call,
        Expr(:curly, :NamedTuple, Expr(:tuple, QuoteNode.(free_names)...)),
        Expr(
            :tuple,
            (:(NoLimits._mcmc_natural_value(getfield($priors, $(QuoteNode(n))), $n)) for n in free_names)...
        )
    )
    θ_nt = :(merge($free_nt, $constants))
    val_exprs = [:(getfield($θ_nt, $(QuoteNode(n)))) for n in fixed_names]
    nt_expr = Expr(
        :call,
        Expr(:curly, :NamedTuple, Expr(:tuple, QuoteNode.(fixed_names)...)),
        Expr(:tuple, val_exprs...)
    )
    θ_expr = :(ComponentArray($nt_expr))
    return assigns, θ_expr
end

# Shared MCMC model epilogue (spliced into both @model bodies): add the batch
# log-likelihood, then the optional extra_objective. extra_objective is a
# negative-log-likelihood cost (-J); @addlogprob! adds a log-density, so add
# +J = -extra_objective(θ_re) (θ_re is natural-scale).
function _mcmc_addlogprob_epilogue(ll::Symbol, extra_objective::Symbol, θ_re::Symbol)
    return (
        :(Turing.@addlogprob! $ll),
        :(
            if $extra_objective !== nothing
                Turing.@addlogprob! -$extra_objective($θ_re)
            end
        )
    )
end

# Model arguments and internal locals as gensyms: a fixed effect is a local of the same
# name in the model body and would shadow them (#467).
_mcmc_syms(names...) = NamedTuple{names}(map(gensym, names))

function _build_turing_model(fixed_names::Vector{Symbol}, free_names::Vector{Symbol})
    key = (Tuple(fixed_names), Tuple(free_names))
    return @lock _MCMC_MODEL_CACHE_LOCK begin
        get!(_MCMC_MODEL_CACHE, key) do
            _define_turing_model(fixed_names, free_names)
        end
    end
end

function _define_turing_model(fixed_names::Vector{Symbol}, free_names::Vector{Symbol})
    fname = gensym(:_mcmc_model)
    s = _mcmc_syms(
        :dm, :cache, :serialization, :priors, :constants, :extra_objective, :θ, :θ_re, :ll
    )
    assigns, θ_expr = _mcmc_theta_reconstruction(fixed_names, free_names, s.priors, s.constants)
    epilogue = _mcmc_addlogprob_epilogue(s.ll, s.extra_objective, s.θ_re)
    ex = quote
        @model function $(fname)(
                $(s.dm), $(s.cache), $(s.serialization), $(s.priors), $(s.constants),
                $(s.extra_objective)
            )
            $(assigns...)
            $(s.θ) = $θ_expr
            $(s.θ_re) = _symmetrize_psd_params($(s.θ), get_fixed(get_model($(s.dm))))
            $(s.ll) = NoLimits.loglikelihood(
                $(s.dm), $(s.θ_re), ComponentArray(); cache = $(s.cache),
                serialization = $(s.serialization)
            )
            $(epilogue...)
        end
    end
    Core.eval(@__MODULE__, ex)
    return fname
end

# Turing's counterpart of the frequentist RE-prior guard (`_re_logpdf_batch`): a proposal for
# which the RE distribution constructor throws — `sqrt` of a negative variance, a non-PD Ω —
# must be rejected, not kill the sampler. Returns `nothing` so the caller scores the draw -Inf.
function _mcmc_re_dist(dists_builder, θ_re, const_cov, model_funs, helpers, re::Symbol)
    try
        return NoLimits._trunc_finite(getproperty(dists_builder(θ_re, const_cov, model_funs, helpers), re))
    catch err
        _is_numeric_error(err) || rethrow(err)
        if !Threads.atomic_cas!(_WARNED_NUMERIC_ERROR, false, true)
            @warn "A numeric error ($(nameof(typeof(err)))) was raised while building the " *
                "random-effect distribution; rejecting this proposal. Warned once per fit."
        end
        return nothing
    end
end

# Support check of the constant RE levels passed via const_re_info: 0 when every fixed level
# lies in the support of its prior, else -Inf. As in `_const_re_prior_logf`, fixed levels are
# conditioned on (#480), so their prior density is not added.
# const_re_info: NamedTuple mapping RE name → (vals::Vector, reps::Vector{Int})
function _mcmc_const_re_prior(
        dm::DataModel, θ_re::ComponentArray, const_re_info,
        model_funs, helpers
    )
    T = eltype(θ_re)
    dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
    for (re, info) in Base.pairs(const_re_info)
        isempty(info.vals) && continue
        for (val, rep) in zip(info.vals, info.reps)
            dist = _mcmc_re_dist(
                dists_builder,
                θ_re, get_const_cov(get_individuals(dm)[rep]), model_funs, helpers, re
            )
            dist === nothing && return convert(T, -Inf)
            v = val isa AbstractVector ? T.(val) : T(val)
            isfinite(_logpdf_ad(dist, v)) || return T(-Inf)
        end
    end
    return zero(T)
end

function _build_turing_model_re(
        fixed_names::Vector{Symbol}, free_names::Vector{Symbol}, re_names::Vector{Symbol}
    )
    key = (Tuple(fixed_names), Tuple(free_names), Tuple(re_names))
    return @lock _MCMC_MODEL_CACHE_LOCK begin
        get!(_MCMC_MODEL_CACHE_RE, key) do
            _define_turing_model_re(fixed_names, free_names, re_names)
        end
    end
end

# Where the random effects of every individual sit in the vector of all of them (the sampled
# levels of each effect in order, then the fixed ones), and the axes of their ComponentArrays.
# Built once per fit: assembling the ComponentArrays by name took most of a NUTS gradient.
struct _MCMCEtaLayout{A}
    pos::Vector{Vector{Int}}
    axes::Vector{A}
    fixed::Vector{Float64}
    n::Int
end

function _mcmc_eta_layout(dm, re_meta::NamedTuple, fixed_maps)
    n = 0
    lookup = map(re_meta) do m
        Dict{Any, Any}(
            map(m.levels) do lvl
                d = m.is_scalar ? 1 : m.dim
                n += d
                lvl => (d == 1 ? n : collect((n - d + 1):n))
            end
        )
    end
    fixed = Float64[]
    for re in keys(re_meta), (lvl, v) in Base.pairs(get(fixed_maps, re, Dict()))
        lookup[re][lvl] = map(x -> (push!(fixed, x); n += 1), v)
    end
    η = map(get_individuals(dm)) do ind
        ComponentArray(
            NamedTuple{keys(re_meta)}(
                map(keys(re_meta)) do re
                    g, at = getfield(get_re_groups(ind), re), lookup[re]
                    g isa AbstractVector || return at[g]
                    length(g) == 1 ? at[g[1]] : [at[gv] for gv in g]
                end
            )
        )
    end
    return _MCMCEtaLayout(map(x -> Vector{Int}(ComponentArrays.getdata(x)), η), map(getaxes, η), fixed, n)
end

# With every fixed effect constant only the samples carry dual numbers, and Turing widens the
# vector of a vector-valued effect to an abstract element type.
_mcmc_eltype(s::AbstractVector{<:Real}) =
    isconcretetype(eltype(s)) ? eltype(s) : mapreduce(typeof, promote_type, s)
_mcmc_eltype(s::AbstractVector) =
    isconcretetype(eltype(s)) ? eltype(eltype(s)) : mapreduce(_mcmc_eltype, promote_type, s)

function _mcmc_eta_vec(lay::_MCMCEtaLayout, samples::NamedTuple)
    all_levels = Vector{promote_type(Float64, map(_mcmc_eltype, values(samples))...)}(undef, lay.n)
    k = 0
    for s in values(samples), v in s, x in v
        all_levels[k += 1] = x
    end
    copyto!(all_levels, k + 1, lay.fixed)
    return map((p, ax) -> ComponentArray(all_levels[p], ax), lay.pos, lay.axes)
end

function _define_turing_model_re(
        fixed_names::Vector{Symbol}, free_names::Vector{Symbol}, re_names::Vector{Symbol}
    )
    fname = gensym(:_mcmc_model_re)
    s = _mcmc_syms(
        :dm, :cache, :serialization, :priors, :constants, :re_meta, :eta_layout,
        :const_covs, :const_re_info, :extra_objective, :θ, :θ_re, :ll
    )
    assigns, θ_expr = _mcmc_theta_reconstruction(fixed_names, free_names, s.priors, s.constants)
    epilogue = _mcmc_addlogprob_epilogue(s.ll, s.extra_objective, s.θ_re)
    sample_blocks = Expr(:block)
    re_val_syms = Symbol[]
    for re in re_names
        re_q = QuoteNode(re)
        meta_sym = Symbol(re, :_meta)
        levels_sym = Symbol(re, :_levels)
        reps_sym = Symbol(re, :_reps)
        vals_sym = Symbol(re, :_vals)
        push!(re_val_syms, vals_sym)
        meta_get = :(getproperty($(s.re_meta), $re_q))
        levels_get = :(getproperty($meta_sym, :levels))
        reps_get = :(getproperty($meta_sym, :reps))
        is_scalar = :(getproperty($meta_sym, :is_scalar))
        dim = :(getproperty($meta_sym, :dim))
        # On a rejected proposal the variable still has to be sampled (a skipped `~` leaves it
        # out of the VarInfo), so it draws from a placeholder and `re_reject` scores -Inf.
        scalar_block = quote
            local $vals_sym = Vector{T}(undef, length($levels_sym))
            for j in eachindex($levels_sym)
                const_cov = $(s.const_covs)[$reps_sym[j]]
                dist = _mcmc_re_dist(
                    dists_builder, $(s.θ_re), const_cov, model_funs, helpers, $re_q
                )
                if dist === nothing
                    re_reject = true
                    $vals_sym[j] ~ Normal(zero(T), one(T))
                else
                    $vals_sym[j] ~ dist
                end
            end
        end
        vector_block = quote
            local $vals_sym = Vector{Vector{T}}(undef, length($levels_sym))
            for j in eachindex($levels_sym)
                const_cov = $(s.const_covs)[$reps_sym[j]]
                dist = _mcmc_re_dist(
                    dists_builder, $(s.θ_re), const_cov, model_funs, helpers, $re_q
                )
                if dist === nothing
                    re_reject = true
                    $vals_sym[j] ~ MvNormal(zeros(T, $dim), Diagonal(ones(T, $dim)))
                else
                    marg = _re_marginals(dist)
                    if marg === nothing
                        $vals_sym[j] ~ dist
                    else
                        # No Bijectors linking for the joint (e.g. Copulas.SklarDist):
                        # sample from the product of marginals (same support, linkable)
                        # and add the log copula density so the prior stays exact.
                        base = product_distribution(marg...)
                        $vals_sym[j] ~ base
                        Turing.@addlogprob! (
                            _logpdf_ad(dist, $vals_sym[j]) -
                                logpdf(base, $vals_sym[j])
                        )
                    end
                end
            end
        end
        push!(sample_blocks.args, :(local $meta_sym = $meta_get))
        push!(sample_blocks.args, :(local $levels_sym = $levels_get))
        push!(sample_blocks.args, :(local $reps_sym = $reps_get))
        push!(
            sample_blocks.args, :(
                if $is_scalar || $dim == 1
                    $scalar_block
                else
                    $vector_block
                end
            )
        )
    end

    re_samples_expr = Expr(
        :call,
        Expr(:curly, :NamedTuple, Expr(:tuple, QuoteNode.(re_names)...)),
        Expr(:tuple, re_val_syms...)
    )

    ex = quote
        @model function $(fname)(
                $(s.dm), $(s.cache), $(s.serialization), $(s.priors), $(s.constants),
                $(s.re_meta), $(s.eta_layout), $(s.const_covs),
                $(s.const_re_info), $(s.extra_objective)
            )
            $(assigns...)
            $(s.θ) = $θ_expr
            $(s.θ_re) = _symmetrize_psd_params($(s.θ), get_fixed(get_model($(s.dm))))
            T = eltype($(s.θ))
            dists_builder = create_random_effect_distribution(get_random(get_model($(s.dm))))
            model_funs = get_model_funs(get_model($(s.dm)))
            helpers = get_helper_funs(get_model($(s.dm)))
            re_reject = false

            $sample_blocks
            if re_reject
                Turing.@addlogprob! -Inf
                return nothing
            end
            Turing.@addlogprob! _mcmc_const_re_prior(
                $(s.dm), $(s.θ_re), $(s.const_re_info), model_funs, helpers
            )
            re_samples = $re_samples_expr

            η_vec = _mcmc_eta_vec($(s.eta_layout), re_samples)
            $(s.ll) = _mcmc_loglikelihood(
                $(s.cache), $(s.dm), $(s.θ_re), η_vec, $(s.serialization)
            )
            $(epilogue...)
        end
    end
    Core.eval(@__MODULE__, ex)
    return fname
end

# Turing takes the AD backend as a sampler field, so `MCMC(adtype = ...)` builds the default
# sampler with it and must agree with a user-supplied gradient-based sampler.
function _mcmc_resolve_sampler(sampler, adtype)
    sampler === nothing &&
        return adtype === nothing ? Turing.NUTS(0.75) : Turing.NUTS(0.75; adtype = adtype)
    adtype === nothing && return sampler
    if hasproperty(sampler, :adtype)
        sampler.adtype == adtype || throw(
            ArgumentError(
                "MCMC: adtype = $(adtype) differs from the sampler's adtype $(sampler.adtype). " *
                    "Pass the backend to the sampler constructor instead, e.g. NUTS(0.75; adtype = $(adtype))."
            )
        )
    else
        @warn "MCMC: adtype = $(adtype) is not used by the gradient-free sampler $(nameof(typeof(sampler)))."
    end
    return sampler
end

_mcmc_n_chains(method::MCMC) =
    Int(get(method.turing_kwargs, :n_chains, get(method.turing_kwargs, :nchains, method.sampler === :bayesvem ? 4 : 1)))

# A prior of the user may have no `insupport` (or no `minimum`, which it calls): its density decides.
function _mcmc_insupport(d, x)
    return try
        insupport(d, x)
    catch err
        err isa MethodError || rethrow()
        lp = try
            logpdf(d, x)
        catch e
            NoLimits._is_numeric_error(e) || rethrow()
            -Inf
        end
        isfinite(lp)
    end
end

# Start of the free fixed effects at θ; Turing draws the random effects from their distributions there.
function _mcmc_start(θ::ComponentArray, priors::NamedTuple, sampler)
    vals = map(keys(priors), values(priors)) do n, pr
        v = getproperty(θ, n)
        # Bijectors cannot link a start outside the prior support (#495).
        x = NoLimits._mcmc_sampling_value(pr, v)
        _mcmc_insupport(NoLimits._mcmc_sampling_dist(pr), x) && isfinite(NoLimits._mcmc_prior_correction(pr, x)) || throw(
            ArgumentError("MCMC: theta_0_untransformed.$(n) = $(v) lies outside the support of its prior $(pr).")
        )
        _mcmc_check_start_edge(n, v, pr, sampler)
        x
    end
    return DynamicPPL.InitFromParams(NamedTuple{keys(priors)}(vals))
end

# Largest R-hat and smallest effective sample size (rank-normalized, bulk and tail; Vehtari et al. 2021) of the
# fixed effects. The limits are those of that paper, with 1.05 for R-hat instead of 1.01. Each chain is split into
# halves, so that a single chain that drifts is found, too.
function _mcmc_convergence(dm::DataModel, chain, n_warmup::Int)
    chain isa MCMCChains.Chains || return (; converged = missing, rhat = missing, ess = missing)
    single = size(chain, 3) == 1
    single && @info "MCMC: R-hat compares the two halves of one chain. That cannot show whether the chain reached the whole posterior; run several, turing_kwargs = (; n_chains = 4)." maxlog = 1
    re = string.(get_re_names(get_random(get_model(dm))), "_vals[")
    names = string.(NoLimits._chain_param_names(chain))
    fixed = [!any(r -> startswith(n, r), re) for n in names]
    any(fixed) || fill!(fixed, true)
    X = permutedims(NoLimits._chain_array3(chain)[(n_warmup + 1):end, fixed, :], (1, 3, 2))
    names, moved = names[fixed], [!allequal(x) for x in eachslice(X; dims = 3)]
    (size(X, 1) < 10 || !any(moved)) && return (; converged = false, rhat = NaN, ess = NaN)      # too few draws, or none moved
    # A matrix is sampled as a whole: an entry that is constant while others move is so by its prior (the zeros of a
    # block matrix, the diagonal of a correlation matrix). Everything else that never moved was not sampled.
    param(n) = first(split(n, '['))
    matrices = Set(param(n) for (n, m) in zip(names, moved) if m && occursin(", ", n))
    stuck = [n for (n, m) in zip(names, moved) if !m && !(param(n) in matrices)]
    if !isempty(stuck)
        @warn "MCMC: the draws are not reliable: $(join(stuck, ", ")) never moved. Raise n_samples, or use a sampler with better proposals for these parameters."
        return (; converged = false, rhat = Inf, ess = 0.0)
    end
    X = X[:, :, moved]
    bulk, tail = MCMCDiagnosticTools.ess_rhat(X; kind = :rank), MCMCDiagnosticTools.ess(X; kind = :tail)
    ok = all(isfinite, bulk.rhat) && all(isfinite, bulk.ess) && all(isfinite, tail)     # not if chains are stuck
    rhat, ess = ok ? (maximum(bulk.rhat), min(minimum(bulk.ess), minimum(tail))) : (Inf, 0.0)
    converged = rhat <= 1.05 && ess >= 400
    converged || @warn "MCMC: the draws are not reliable: largest R-hat = $(round(rhat; digits = 3)) (needs at most 1.05), smallest effective sample size = $(floor(Int, ess)) (needs at least 400). $(rhat > 1.05 ? "The $(single ? "halves of the chain" : "chains") disagree: raise n_adapt and n_samples, or check the model and its priors." : "Raise n_samples.")"
    return (; converged, rhat, ess)
end

function _mcmc_result(
        dm::DataModel, method::MCMC, args, fit_kwargs::NamedTuple, chain, sampler, n_samples, n_warmup::Int, n_adapt, notes
    )
    (; converged, rhat, ess) = _mcmc_convergence(dm, chain, n_warmup)
    summary = FitSummary(
        _mcmc_objective(chain, n_warmup), converged,
        FitParameters(ComponentArray(), ComponentArray()),
        NamedTuple()
    )
    diagnostics = FitDiagnostics(
        (;), (sampler = sampler,),
        (; n_samples, n_adapt = n_warmup, n_adapt_requested = n_adapt, rhat, ess),
        NamedTuple()
    )
    notes = NoLimits._mcmc_notes(dm, notes, fit_kwargs)
    result = MCMCResult(chain, sampler, n_samples, notes, get_df(dm)[:, get_obs_cols(dm)])
    res = FitResult(
        method, result, summary, diagnostics,
        fit_kwargs.store_data_model ? dm : nothing, args, fit_kwargs
    )
    return _with_posterior_params(res, dm; rng = fit_kwargs.rng)
end

function NoLimits._mcmc_fit_impl(
        dm::DataModel, method::MCMC, args...;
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
    isempty(keys(penalty)) ||
        error("MCMC does not support penalty terms. Use priors and MAP instead.")

    fe = get_fixed(get_model(dm))
    _warn_if_scaled_params(fe; method_name = "MCMC")
    priors = get_priors(fe)
    fixed_names = get_names(fe)
    fixed_set = Set(fixed_names)
    for name in keys(constants)
        name in fixed_set || error("Unknown constant parameter $(name).")
    end
    free_names = [n for n in fixed_names if !(n in keys(constants))]
    if isempty(free_names) && isempty(re_names)
        error("MCMC requires at least one sampled parameter. For fixed-effects-only models, leave at least one fixed effect free.")
    end
    NoLimits._require_all_priors(priors, free_names, "MCMC")
    method.sampler === :bayesvem || NoLimits._check_transition_matrix_priors(fe, free_names, "MCMC")
    if theta_0_untransformed !== nothing
        for n in fixed_names
            hasproperty(theta_0_untransformed, n) ||
                error("theta_0_untransformed is missing parameter $(n).")
        end
    end

    cache = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = serialization, force_saveat = true
    )

    θ_template = get_θ0_untransformed(fe)
    priors_nt = NoLimits._turing_priors(fe, free_names)
    model = nothing
    if isempty(re_names)
        method.sampler === :bayesvem &&
            throw(ArgumentError("MCMC: sampler = :bayesvem needs a model with random effects. Use the default sampler."))
        fname = _build_turing_model(fixed_names, free_names)
        model_fn = Base.invokelatest(getfield, @__MODULE__, fname)
        model = Base.invokelatest(
            model_fn, dm, cache, serialization, priors_nt, constants, extra_objective
        )
    else
        fixed_maps = _normalize_constants_re(dm, constants_re)
        # Validate constants_re shape and dimensions before launching Turing.
        _build_constants_cache(dm, fixed_maps)
        const_covs = [get_const_cov(ind) for ind in get_individuals(dm)]
        dists_builder = create_random_effect_distribution(get_random(get_model(dm)))
        model_funs = get_model_funs(get_model(dm))
        helpers = get_helper_funs(get_model(dm))
        re_pairs = Pair{Symbol, Any}[]
        const_re_info_pairs = Pair{Symbol, Any}[]
        for re in re_names
            reps_map = Dict{Any, Int}()
            for (i, ind) in enumerate(get_individuals(dm))
                g = getfield(get_re_groups(ind), re)
                if g isa AbstractVector
                    for gv in g
                        haskey(reps_map, gv) || (reps_map[gv] = i)
                    end
                else
                    haskey(reps_map, g) || (reps_map[g] = i)
                end
            end
            levels_all = getfield(get_re_group_info(dm).values, re)
            fixed = haskey(fixed_maps, re) ? getfield(fixed_maps, re) : Dict{Any, Any}()
            levels_free = Any[]
            reps = Int[]
            for lvl in levels_all
                haskey(fixed, lvl) && continue
                push!(levels_free, lvl)
                push!(reps, reps_map[lvl])
            end
            dim = 0
            is_scalar = true
            if !isempty(levels_free)
                rep = reps[1]
                θ0_re = _symmetrize_psd_params(get_θ0_untransformed(fe), fe)
                dists = dists_builder(θ0_re, const_covs[rep], model_funs, helpers)
                dist = getproperty(dists, re)
                is_scalar = dist isa Distributions.UnivariateDistribution
                dim = is_scalar ? 1 : length(dist)
                dim == 0 && error("Random effect $(re) has zero dimension.")
            end
            push!(
                re_pairs,
                re => _MCMCReMeta(levels_free, reps, dim, is_scalar)
            )
            # Collect constant-level (val, rep_idx) pairs for this RE.
            const_vals = Any[]
            const_reps = Int[]
            for (lvl, val) in pairs(fixed)
                haskey(reps_map, lvl) || continue
                push!(const_vals, val)
                push!(const_reps, reps_map[lvl])
            end
            push!(const_re_info_pairs, re => (vals = const_vals, reps = const_reps))
        end
        re_meta = NamedTuple(re_pairs)
        # constants_re can pin every level, leaving nothing to sample (#480).
        isempty(free_names) && all(m -> isempty(m.levels), values(re_meta)) &&
            error("MCMC requires at least one sampled parameter. All fixed effects are constants and constants_re fixes every random-effect level; leave at least one parameter free.")
        lay = _mcmc_eta_layout(dm, re_meta, fixed_maps)
        method.sampler === :bayesvem &&
            return _mcmc_from_fit(dm, method, args, fit_kwargs, priors_nt, re_meta, lay)
        const_re_info = NamedTuple(const_re_info_pairs)
        fname = _build_turing_model_re(fixed_names, free_names, re_names)
        lik = _MCMCLikelihood(cache, NoLimits._flat_positions(θ_template, free_names))
        model_fn = Base.invokelatest(getfield, @__MODULE__, fname)
        model = Base.invokelatest(
            model_fn, dm, lik, serialization, priors_nt, constants,
            re_meta, lay, const_covs, const_re_info,
            extra_objective
        )
    end
    model = _invokelatest_model(model)
    # `nothing` is the Turing-free sentinel MCMC() carries; resolve it here.
    sampler = _mcmc_resolve_sampler(method.sampler, method.adtype)
    run_sampler = isempty(re_names) ? sampler : _mcmc_per_individual(sampler)
    sampler_defaults = _mcmc_sampler_defaults(sampler)
    n_samples = get(method.turing_kwargs, :n_samples, sampler_defaults.n_samples)
    n_adapt = get(method.turing_kwargs, :n_adapt, sampler_defaults.n_adapt)
    # HMCDA keeps its own adaptation count; only `nadapts` overrides it (#559).
    sampler isa HMCDA && haskey(method.turing_kwargs, :n_adapt) &&
        @warn "MCMC: turing_kwargs.n_adapt has no effect on HMCDA, which adapts for its own n_adapts = $(sampler.n_adapts). Set the count in the sampler, HMCDA(n_adapts, δ, λ), or pass nadapts in turing_kwargs."
    # Several chains go through Turing's multi-chain method (#495).
    n_chains = _mcmc_n_chains(method)
    parallel = get(method.turing_kwargs, :parallel, MCMCSerial())
    turing_kwargs = Base.structdiff(
        method.turing_kwargs,
        (n_samples = 0, n_adapt = 0, n_chains = 0, nchains = 0, parallel = 0)
    )
    haskey(turing_kwargs, :progress) ||
        (turing_kwargs = merge(turing_kwargs, (progress = method.progress,)))
    haskey(turing_kwargs, :verbose) ||
        (turing_kwargs = merge(turing_kwargs, (verbose = false,)))
    if !haskey(turing_kwargs, :initial_params)
        init = if theta_0_untransformed !== nothing
            _mcmc_start(theta_0_untransformed, priors_nt, sampler)
        else
            try
                _mcmc_start(θ_template, priors_nt, sampler)
            catch err
                err isa ArgumentError || rethrow()
                nothing         # a declared value without prior density: Turing's random start
            end
        end
        init === nothing || (
            turing_kwargs = merge(
                turing_kwargs, (initial_params = n_chains == 1 ? init : fill(init, n_chains),)
            )
        )
    elseif theta_0_untransformed !== nothing
        @debug "theta_0_untransformed ignored because turing_kwargs already specifies initial_params."
    end

    # Turing >=0.45 defaults to FlexiChains; keep the historical MCMCChains.Chains return
    # type (consumed by get_chain, UQ, summaries, serialization, plotting). A user can still
    # opt into a different chain type via turing_kwargs.
    haskey(turing_kwargs, :chain_type) ||
        (turing_kwargs = merge(turing_kwargs, (chain_type = MCMCChains.Chains,)))
    # Turing's adaptive Hamiltonian samplers take `nadapts`; the `adapt` keyword this
    # adapter used to pass was absorbed by `kwargs...` and never controlled adaptation,
    # so the requested count was silently replaced by the sampler default (#335).
    is_adaptive = _mcmc_is_adaptive(sampler)
    adapt_kw = (is_adaptive && !haskey(turing_kwargs, :nadapts)) ? (; nadapts = n_adapt) : (;)
    # Turing's post-sample hook fails on a single draw without adaptation (#495).
    NoLimits._mcmc_sampler_kind(sampler) in (:hmc, :nuts) && n_samples < 2 &&
        (is_adaptive ? get(turing_kwargs, :nadapts, n_adapt) : 0) == 0 && throw(
        ArgumentError(
            "MCMC: $(nameof(typeof(sampler))) needs n_samples >= 2 (or n_adapt >= 1 with NUTS). Got n_samples = $(n_samples), n_adapt = 0."
        )
    )
    chain = if n_chains == 1
        Turing.sample(rng, model, run_sampler, n_samples; adapt_kw..., turing_kwargs...)
    else
        Turing.sample(
            rng, model, run_sampler, parallel, n_samples, n_chains; adapt_kw..., turing_kwargs...
        )
    end

    # Turing discards the adaptation iterations before returning, so the retained chain
    # normally holds NO warmup rows. Everything downstream (posterior means, chain UQ,
    # the objective summary) drops `n_adapt` rows from the STORED chain, so record the
    # rows that are actually there instead of the number requested (#335).
    warmup = _mcmc_warmup_rows(sampler, turing_kwargs, n_adapt, n_samples)
    n_adapt_eff = warmup.requested
    n_warmup = clamp(warmup.rows, 0, max(0, size(chain, 1) - 1))

    return _mcmc_result(
        dm, method, args, fit_kwargs, chain, sampler, n_samples, n_warmup, n_adapt_eff, NamedTuple()
    )
end
