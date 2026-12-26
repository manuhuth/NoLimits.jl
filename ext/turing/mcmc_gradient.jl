# Gradient of the MCMC model with random effects, individual by individual. ForwardDiff through the
# Turing model takes ⌈D/12⌉ passes (D = all sampled coordinates) and each pass walks through every
# random-effect level, so one gradient costs O(N²) even with the stored likelihood gradient of
# `_MCMCLikelihood`. Here every part is differentiated only in what it depends on: the priors in
# the fixed effects, a level's prior in the fixed effects of its distribution and its own value,
# an individual's likelihood in the fixed effects of the outcome and its own random effects.
# Turing calls it like any AD backend, so samplers, chains and starts stay Turing's.
const _PPL_BACKEND = pkgversion(DynamicPPL) >= v"0.42"
struct _PerIndividualAD <: DynamicPPL.ADTypes.AbstractADType end

# Only a sampler that moves all variables at once: inside Gibbs the model is conditioned.
_mcmc_per_individual(sampler) = sampler
_mcmc_per_individual(s::NUTS{<:DynamicPPL.ADTypes.AutoForwardDiff}) = NUTS(
    s.n_adapts, s.δ, s.max_depth, s.Δ_max, s.ϵ, Turing.Inference.getmetricT(s); adtype = _PerIndividualAD()
)
_mcmc_per_individual(s::HMCDA{<:DynamicPPL.ADTypes.AutoForwardDiff}) = HMCDA(
    s.n_adapts, s.δ, s.λ, s.ϵ, Turing.Inference.getmetricT(s); adtype = _PerIndividualAD()
)
_mcmc_per_individual(s::HMC{<:DynamicPPL.ADTypes.AutoForwardDiff}) =
    HMC(s.ϵ, s.n_leapfrog, Turing.Inference.getmetricT(s); adtype = _PerIndividualAD())

_from_linked(d) = Bijectors.VectorBijectors.from_linked_vec(d)
_linked(d, x) = Bijectors.VectorBijectors.to_linked_vec(d)(x)

# [log prior in linked space - extra objective; natural free θ] in the linked free fixed effects.
struct _MCMCTheta{P, T, F, X} <: Function
    priors::P
    ranges::Vector{UnitRange{Int}}
    θ0::T
    free::Vector{Int}
    fe::F
    extra::X
end
function (f::_MCMCTheta)(u)
    lp, θ = zero(eltype(u)), eltype(u)[]
    for (pr, r) in zip(values(f.priors), f.ranges)
        d = NoLimits._mcmc_sampling_dist(pr)
        x, lj = Bijectors.with_logabsdet_jacobian(_from_linked(d), u[r])
        lp += logpdf(d, x) + lj + NoLimits._mcmc_prior_correction(pr, x)
        v = NoLimits._mcmc_natural_value(pr, x)
        v isa AbstractArray ? append!(θ, vec(v)) : push!(θ, v)
    end
    if f.extra !== nothing
        lp -= f.extra(_symmetrize_psd_params(NoLimits._theta_with(f.θ0, f.free, θ), f.fe))
    end
    return vcat(lp, θ)
end

# Log-likelihood of individual `i` in [θ[o]; η_i]; one per likelihood cache.
mutable struct _MCMCOutcome{D, C, T, F, A} <: Function
    dm::D
    cache::C
    θ::T
    o::Vector{Int}
    fe::F
    axs::Vector{A}
    i::Int
end
function (f::_MCMCOutcome)(z)
    p = length(f.o)
    θ = _symmetrize_psd_params(NoLimits._theta_with(f.θ, f.o, view(z, 1:p)), f.fe)
    ll = _loglikelihood_individual(f.dm, f.i, θ, ComponentArray(z[(p + 1):end], f.axs[f.i]), f.cache)
    return convert(eltype(z), NoLimits._ind_weighted(f.dm, f.i, ll))
end

const _PrepSupertype = _PPL_BACKEND ? Any : DynamicPPL.DI.GradientPrep{Nothing}
struct _MCMCDensity{D, F, T, M, B, V, U, H, L, O, K} <: _PrepSupertype
    dm::D
    thetaf::F
    θ0::T
    pu::Int                       # number of linked free fixed effects
    free::Vector{Int}             # positions in θ: free,
    q::Vector{Int}                # free and in a random-effect distribution
    io::Vector{Int}               # positions in `free` of the outcome-side ones and of `q`
    iq::Vector{Int}
    re_meta::M
    builder::B
    covs::V
    funs::U
    helpers::H
    lay::L
    shared::Vector{Bool}          # the distribution is the same for all levels (no covariates)
    lens::Vector{Int}             # linked length of one level
    outcomes::Vector{O}
    configs::Vector{Dict{Int, Any}}
    const_re::K
    D::Int
end

function _MCMCDensity(model::DynamicPPL.Model)
    dm, lik, _, priors, constants, re_meta, lay, covs, const_re, extra = values(model.args)
    fe, re = get_fixed(get_model(dm)), get_random(get_model(dm))
    θ00 = get_θ0_untransformed(fe)
    θ0 = ComponentArray(
        NamedTuple(n => haskey(constants, n) ? constants[n] : getproperty(θ00, n) for n in get_names(fe))
    )
    pu, ranges = 0, UnitRange{Int}[]
    for (n, pr) in Base.pairs(priors)
        l = length(_linked(NoLimits._mcmc_sampling_dist(pr), NoLimits._mcmc_sampling_value(pr, getproperty(θ0, n))))
        push!(ranges, (pu + 1):(pu + l))
        pu += l
    end
    free, syms = lik.free, NoLimits.get_re_syms(re)
    o = intersect(free, NoLimits._theta_split_obs_re(dm, θ0)[1])
    q = intersect(free, NoLimits._flat_positions(θ0, [n for n in get_names(fe) if any(s -> n in s, values(syms))]))
    builder, funs, helpers = create_random_effect_distribution(re), get_model_funs(get_model(dm)), get_helper_funs(get_model(dm))
    shared = [isdisjoint(keys(first(covs)), syms[r]) for r in keys(re_meta)]
    lens = map(collect(Base.pairs(re_meta))) do (r, m)
        isempty(m.levels) && return 0
        d = getproperty(builder(_symmetrize_psd_params(θ0, fe), covs[m.reps[1]], funs, helpers), r)
        d0 = _mcmc_base_dist(d)
        length(_linked(d0, rand(Random.Xoshiro(1), d0)))
    end
    caches = lik.cache isa Vector ? lik.cache : [lik.cache]
    outcomes = [_MCMCOutcome(dm, c, copy(θ0), o, fe, lay.axes, 1) for c in caches]
    at = Dict(p => j for (j, p) in enumerate(free))
    return _MCMCDensity(
        dm, _MCMCTheta(priors, ranges, θ0, free, fe, extra), θ0, pu, free, q, [at[p] for p in o], [at[p] for p in q],
        re_meta, builder, covs, funs, helpers, lay, shared, lens, outcomes, [Dict{Int, Any}() for _ in outcomes], const_re,
        pu + sum(length(m.levels) * l for (m, l) in zip(values(re_meta), lens); init = 0)
    )
end

# The distribution whose link Turing uses (see the vector block of `_define_turing_model_re`).
function _mcmc_base_dist(d)
    marg = _re_marginals(d)
    return marg === nothing ? d : product_distribution(marg...)
end

function _level_dist(P, θv, zq, re, rep)
    θ = _symmetrize_psd_params(NoLimits._theta_with(θv, P.q, zq), P.thetaf.fe)
    return NoLimits._trunc_finite(getproperty(P.builder(θ, P.covs[rep], P.funs, P.helpers), re))
end

_pullback(out, gf) = out[1] + dot(gf, view(out, 2:length(out)))

function _jacobian(f, z)
    isempty(z) && (y = f(z); return y, zeros(length(y), 0))
    J = ForwardDiff.jacobian(f, z)
    return Vector{Float64}(f(z)), J
end

# d/dμ and d/dσ of Σ_j log N(b_j; μ, σ); d/db_j is added to `g`.
function _normal_levels!(g, b, μ, σ)
    lp, sμ, sσ = 0.0, 0.0, 0.0
    @inbounds for j in eachindex(b, g)
        r = (b[j] - μ) / σ
        lp -= r^2 / 2
        g[j] -= r / σ
        sμ += r / σ
        sσ += (r^2 - 1) / σ
    end
    return lp - length(b) * (log(σ) + log(2π) / 2), sμ, sσ
end

function _mcmc_outcome_block!(P, t, θv, b, inds, lls, gs)
    f = P.outcomes[t]
    copyto!(f.θ, θv)
    θo = θv[f.o]
    for i in inds
        lls[i], gs[i] = _mcmc_outcome!(f, P.configs[t], θo, b, P.lay.pos[i], i)
    end
    return nothing
end
# Log-likelihood of individual i with the random effects b[pos] and its gradient in [θo; b[pos]]
function _mcmc_outcome!(f::_MCMCOutcome, configs, θo, b, pos, i)
    z = vcat(θo, view(b, pos))
    g = zeros(length(z))
    iszero(NoLimits._ind_weight(f.dm, i)) && return 0.0, g
    f.i = i
    # one pass, and so one ODE solve, up to 16 derivatives (ForwardDiff's default ends at 12)
    cfg = get!(() -> ForwardDiff.GradientConfig(f, z, NoLimits._hess_chunk(length(z), 16)), configs, length(z))
    return _outcome_gradient!(g, f, z, cfg)::Float64, g
end
_outcome_gradient!(g, f::F, z, cfg::C) where {F, C} =
    ForwardDiff.DiffResults.value(ForwardDiff.gradient!(ForwardDiff.DiffResults.MutableDiffResult(0.0, (g,)), f, z, cfg))

function _mcmc_density_gradient(P::_MCMCDensity, x)
    try
        return __mcmc_density_gradient(P, x)
    catch err   # as `_mcmc_re_dist`: a point without a valid random-effect distribution is rejected
        _is_numeric_error(err) || rethrow()
        return -Inf, zeros(length(x))
    end
end
function __mcmc_density_gradient(P::_MCMCDensity, x)
    nf, pu, N = length(P.free), P.pu, length(P.lay.pos)
    reject = (-Inf, zeros(length(x)))
    u = x[1:pu]
    out = P.thetaf(u)
    lp = out[1]
    isfinite(lp) || return reject
    θv = NoLimits._theta_with(P.θ0, P.free, view(out, 2:(nf + 1)))
    g, gf = zeros(length(x)), zeros(nf)
    b = Vector{Float64}(undef, P.lay.n)
    links = Tuple{UnitRange{Int}, UnitRange{Int}, Matrix{Float64}}[]
    kx, kb = pu, 0        # last position used in x and in b
    for (r, (re, m)) in enumerate(Base.pairs(P.re_meta))
        nl, d, l = length(m.levels), m.is_scalar ? 1 : m.dim, P.lens[r]
        nl == 0 && continue
        nq = length(P.q)
        for js in (P.shared[r] ? (1:nl,) : (j:j for j in 1:nl))
            if m.is_scalar && _level_dist(P, θv, view(θv, P.q), re, m.reps[first(js)]) isa Normal
                ix, ib = kx .+ js, kb .+ js
                ms, Jm = _jacobian(zq -> (D = _level_dist(P, θv, zq, re, m.reps[first(js)]); [D.μ, D.σ]), θv[P.q])
                b[ib] .= view(x, ix)
                v, sμ, sσ = _normal_levels!(view(g, ix), view(b, ib), ms[1], ms[2])
                lp += v
                gf[P.iq] .+= view(Jm, 1, :) .* sμ .+ view(Jm, 2, :) .* sσ
                push!(links, (ix, ib, zeros(0, 0)))
                continue
            end
            for j in js
                ix, ib = (kx + (j - 1) * l + 1):(kx + j * l), (kb + (j - 1) * d + 1):(kb + j * d)
                v, Jl = _jacobian(vcat(θv[P.q], x[ix])) do z
                    D = _level_dist(P, θv, view(z, 1:nq), re, m.reps[j])
                    y, lj = Bijectors.with_logabsdet_jacobian(_from_linked(_mcmc_base_dist(D)), z[(nq + 1):end])
                    lpy = _re_marginals(D) === nothing ? logpdf(D, y) : _logpdf_ad(D, y)
                    vcat(lpy + lj, y)
                end
                lp += v[1]
                b[ib] .= view(v, 2:(d + 1))
                gf[P.iq] .+= view(Jl, 1, 1:nq)
                g[ix] .+= view(Jl, 1, (nq + 1):(nq + l))
                push!(links, (ix, ib, Jl[2:end, :]))
            end
        end
        kx += nl * l
        kb += nl * d
    end
    copyto!(b, kb + 1, P.lay.fixed)
    lp += _mcmc_const_re_prior(P.dm, _symmetrize_psd_params(θv, P.thetaf.fe), P.const_re, P.funs, P.helpers)
    isfinite(lp) || return reject
    lls, gs = zeros(N), Vector{Vector{Float64}}(undef, N)
    nt = length(P.outcomes)
    if nt > 1
        nb = 8nt        # blocks, not single individuals: a closed-form individual takes about a microsecond
        NoLimits._greedy_foreach(nb, nt) do c, t
            _mcmc_outcome_block!(P, t, θv, b, ((c - 1) * N ÷ nb + 1):(c * N ÷ nb), lls, gs)
        end
    else
        _mcmc_outcome_block!(P, 1, θv, b, 1:N, lls, gs)
    end
    lp += sum(lls)
    isfinite(lp) || return reject
    gb, po = zeros(P.lay.n), length(P.io)
    for (gi, pos) in zip(gs, P.lay.pos)
        for (j, k) in enumerate(P.io)
            gf[k] += gi[j]
        end
        for (j, k) in enumerate(pos)
            gb[k] += gi[po + j]
        end
    end
    for (ix, ib, Jb) in links
        if isempty(Jb)      # natural = sampled value
            g[ix] .+= view(gb, ib)
        else
            gl = Jb' * gb[ib]
            gf[P.iq] .+= view(gl, 1:length(P.q))
            g[ix] .+= view(gl, (length(P.q) + 1):length(gl))
        end
    end
    # the pull-back as the gradient of a scalar: the Jacobian of θ would be dense in the number of weights
    pu > 0 && (g[1:pu] .= ForwardDiff.gradient(v -> _pullback(P.thetaf(v), gf), u))
    return lp, g
end

function _mcmc_prepare(model, x)
    P = _MCMCDensity(model)
    P.D == length(x) || error("MCMC: the sampler works on $(length(x)) coordinates, the model has $(P.D).")
    return P
end
# DynamicPPL calls AD backends through AbstractPPL since 0.42 and through DifferentiationInterface before.
@static if _PPL_BACKEND
    DynamicPPL.AbstractPPL.prepare(::_PerIndividualAD, f, x::AbstractVector{<:Real}; context::Tuple, kwargs...) =
        _mcmc_prepare(first(context), x)
    DynamicPPL.AbstractPPL.value_and_gradient!!(P::_MCMCDensity, x::AbstractVector{<:Real}) =
        _mcmc_density_gradient(P, x)
else
    DynamicPPL.DI.prepare_gradient(
        f::F, ::_PerIndividualAD, x, contexts::Vararg{DynamicPPL.DI.Context, C}; strict::Val = Val(true)
    ) where {F, C} = _mcmc_prepare(DynamicPPL.DI.unwrap(first(contexts)), x)
    DynamicPPL.DI.value_and_gradient(
        f::F, P::_MCMCDensity, ::_PerIndividualAD, x, contexts::Vararg{DynamicPPL.DI.Context, C}
    ) where {F, C} = _mcmc_density_gradient(P, x)
end
