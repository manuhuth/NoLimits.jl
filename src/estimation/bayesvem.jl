# BayesVEM: variational Bayes for mixed-effects models (#734).
#
# z are the free fixed effects on the transformed scale, q(z) = N(m, L L'). A batch with
# random effects b and prior N(μ(z), P(z)⁻¹) has q(b | z) = prior × Gaussian site:
#     precision   Q(z) = P(z) + a(z) Λ
#     mean        m + Q(z)⁻¹ (P(z) (μ(z) - m) + a(z) (h + G δ(z)))
#     δ(z) = (z - z0)[o] ./ so,   a(z) = exp(c'δ(z)),
# m: the reference mean, o: the coordinates of z that enter the likelihood itself. The random
# effects follow the parameters of their distribution exactly; Λ, h, G (per batch) and c
# describe the likelihood. This is the exact conditional posterior for a linear Gaussian model
# with its fixed effects on the identity scale and one residual sd on the log scale, if every
# coordinate of o has a slope. Other random-effect distributions: the same on the standardized
# u of the prior transport (P = I, μ = 0, o = all).
#
# Two stages: a point mass at z in rounds that rescale z to unit curvature (`_bv_start`), then
# q(z) and the sites together on fixed joint nodes (`_bv_joint`), checked on fresh nodes. With
# many coordinates the second stage takes new nodes in every step instead.

export BayesVEM

"""
    BayesVEM(; theta_family = :auto, n_theta_draws = :auto, kwargs...)

Variational Bayes for models with random effects and priors on all free fixed effects: a
fast approximation of the joint posterior of fixed and random effects. It maximizes the
lower bound

```math
\\log p(y) \\ge E_{q(z)}\\Big[\\log p(\\theta(z)) + \\log\\Big|\\det \\frac{\\partial \\theta}{\\partial z}\\Big|
    + \\sum_i w_i \\Big(E_{q(b_i | z)}[\\log p(y_i | b_i, \\theta(z))]
    - \\mathrm{KL}\\big(q(b_i | z) \\,\\|\\, p(b_i | \\theta(z))\\big)\\Big)\\Big] + H[q(z)]
```

over a Gaussian `q(z)` of the free fixed effects on their transformed (unconstrained)
scale `z` and Gaussian distributions `q(b_i | z)` of the random effects of each batch.
`q(b_i | z)` is the random-effect distribution at `z` times a Gaussian factor that
stands for the data: its mean and precision follow the parameters of the random-effect
distribution exactly and the other fixed effects through fitted slopes. This dependence keeps
the posterior standard deviations of the fixed effects realistic; a `q(b_i)` that does not
depend on `z` makes them too small.

The fit has two stages. The first one holds `z` at a point, starts from the empirical Bayes
modes at the start values and rescales `z` to unit posterior curvature. The second one fits
`q(z)` and all `q(b_i | z)` on `n_theta_draws` fixed joint draws. The bound and its gradient
are then evaluated on fresh draws.

# Keyword Arguments
- `theta_family = :auto`: covariance of `q(z)`. `:auto` takes the correlations of `z` from
  the posterior curvature of the first stage and fits the scales; the weights of neural
  networks (`NNParameters`) get no correlations. `:dense` fits the full covariance,
  `:diagonal` uses no correlations.
- `n_theta_draws = :auto`: joint draws of `z` and the random effects. `:auto` starts with 64
  (at least twice the number of free coordinates plus random effects of a batch) and doubles
  them, up to 512, while the gradient of the bound on fresh draws exceeds 0.25 posterior
  standard deviations. With more than 256 free coordinates it runs `maxiters` steps of Adam
  with 16 new draws each instead. An integer fixes the number.
- `optimizer`, `optim_kwargs`, `adtype`, `lb`, `ub`, `ignore_model_bounds` and `ebe_*` as for
  [`VEM`](@ref). `lb`/`ub` and model bounds act on the mean of `q(z)`. An Optimisers.jl rule
  applies to the second stage and takes new draws in every step.
  `adtype = AutoEnzyme()` needs Gaussian random effects and is faster from several hundred
  network weights on.

`fit_model` rejects `penalty` and `extra_objective`. The point estimate (`get_params`) is
`θ` at the mean of `q(z)`. `get_objective` is the negative bound on the fresh draws, also stored
as `get_notes(res).elbo`; `get_notes(res).theta_q` holds `q(z)` (`mean`, lower-triangular
`scale`, `family`), and `get_notes(res).fresh_gradient` the gradient on the fresh draws. A
fit with a gradient above 0.5 is reported as not converged: its result still depends on the
draws. [`sample_posterior`](@ref) draws natural-scale fixed effects from `q`, and
`compute_uq` gives posterior intervals from these draws. [`compute_uq`](@ref) with
`method = :importance` corrects the fixed-effect posterior with importance weights and
estimates the log evidence.
"""
struct BayesVEM{V <: VEM} <: FittingMethod
    vem::V
    theta_family::Symbol
    n_theta_draws::Int   # 0: :auto
end

function BayesVEM(; theta_family = :auto, n_theta_draws = :auto, kwargs...)
    theta_family = _as_symbol(theta_family)
    theta_family in (:auto, :diagonal, :dense) ||
        error("BayesVEM: theta_family must be :auto, :diagonal or :dense. Got: $theta_family")
    S = n_theta_draws === :auto ? 0 : n_theta_draws
    (S isa Integer && (S >= 2 || n_theta_draws === :auto) && iseven(S)) ||
        error("BayesVEM: n_theta_draws must be :auto or an even integer ≥ 2. Got: $n_theta_draws")
    for k in keys(kwargs)
        (k in (:optimizer, :optim_kwargs, :adtype, :lb, :ub, :ignore_model_bounds) || startswith(string(k), "ebe_")) ||
            throw(ArgumentError("BayesVEM: `$k` is not a BayesVEM option."))
    end
    return BayesVEM(VEM(; kwargs..., refine = false, n_is = 0), theta_family, Int(S))
end

_base_method(m::BayesVEM) = m.vem
_update_schedule(m::BayesVEM) = _update_schedule(m.vem)

# A BayesVEM fit, also after `load_fit`.
function _is_bayesvem_fit(res::FitResult)
    r = get_result(res)
    return hasproperty(r, :notes) && r.notes isa NamedTuple && haskey(r.notes, :theta_q)
end

function _bayesvem_sample_posterior(
        res::FitResult; n_draws::Int = 1000, rng::AbstractRNG = Random.default_rng(),
        return_names::Bool = false
    )
    n_draws >= 1 || error("n_draws must be >= 1.")
    q = get_notes(res).theta_q
    d = _bv_natural_draws(res, q.mean .+ q.scale * randn(rng, length(q.mean), n_draws))
    return return_names ? d : d.draws
end

# Natural-scale values of the free fixed effects at the columns of Z, one row each, named as the
# chain keys (structured Lie slots stay on their free coordinates, as for VI).
function _bv_natural_draws(res::FitResult, Z::Matrix{Float64})
    dm = get_data_model(res)
    dm === nothing && error("Posterior draws of a BayesVEM fit need the DataModel; fit with store_data_model = true or load_fit with dm.")
    fe = get_fixed(get_model(dm))
    names = get_notes(res).theta_q.free_names
    θt = get_params(res; scale = :transformed)
    free_idx = _bv_free_idx(θt, names)
    inv_transform = get_inverse_transform(fe)
    slots = _structured_lie_slots(fe, names)
    base = Vector{Float64}(ComponentArrays.getdata(θt))
    draws = Matrix{Float64}(undef, size(Z, 2), size(Z, 1))
    for d in axes(Z, 2)
        z = Z[:, d]
        c = _natural_coords_from_free(fe, inv_transform(_merge_free_into_full(base, free_idx, z, getaxes(θt))), z, names)
        for j in eachindex(slots)
            slots[j] === :eigen && (c[j] = z[j])
        end
        draws[d, :] .= c
    end
    return (draws = draws, names = _chain_keys_for_free(fe, names))
end

# positions of the free fixed effects in the full vector θt
function _bv_free_idx(θt::ComponentArray, free_names)
    idx = ComponentArray(collect(1:length(θt)), getaxes(θt))
    return reduce(vcat, [vec(collect(getproperty(idx, n))) for n in free_names])
end

# Values chosen on the benchmark of #734 (88 classic and 25 other models).
# Joint nodes, doubled up to _BV_MAX_NODES while the gradient of the bound on fresh nodes exceeds
# _BV_GRAD_TOL posterior sds; an Optimisers.jl rule takes _BV_STEP_NODES new ones in every step.
const _BV_NODES = 64
const _BV_MAX_NODES = 512
const _BV_GRAD_TOL = 0.25
const _BV_STEP_NODES = 16
# Free coordinates up to which every round of the start uses the exact curvature. Up to
# _BV_MAX_NODES coordinates it is computed in some rounds.
const _BV_DENSE_MAX = 50
# Likelihood coordinates of z with slopes (smallest blocks first), and free coordinates up to
# which :auto has correlations.
const _BV_SLOPE_MAX = 200
const _BV_SCALE_MAX = 2000
# A run stops once 5 iterations together gain less (nats).
const _BV_GAIN_TOL = 5.0e-3
# Distance of the mean of q(z) from the edge of a prior, in sds, below which the fit warns: converged fits that were
# much too narrow had 2 to 4.2 in simulations.
const _BV_EDGE_SDS = 4.5
const _BV_SUPPORT_HINT = "a scale that matches the support of the prior (:log for (0, Inf), Logit(a, b) for (a, b)) or a prior that covers the whole scale"

struct _BVProblem{DM, TF, PF, IN, CC, CA, RV}
    dm::DM
    θu_of::TF
    glob::PF                         # (z, cache) -> θ-only log density: prior, Jacobian, fixed levels
    infos::IN
    const_cache::CC
    caches::CA
    p::Int
    o::Vector{Int}
    e::Vector{Int}                   # coordinates of z in the random-effect distributions
    gauss::Bool
    nb::Vector{Int}
    w::Vector{Float64}
    cls::Vector{Int}                 # batches with the same random-effect prior share a class
    reps::Vector{Int}
    ranges::Vector{UnitRange{Int}}   # block of each batch in x
    nθ::Int                          # x[1:nθ]: [m̃; log diag T; lower T (dense); c̃]
    family::Symbol
    np::Int                          # slopes in z[o[1:np]]: columns of G, entries of c
    rev::RV                          # nothing (ForwardDiff) or _BVRev
end

# Reverse mode (`adtype` = AutoEnzyme) for the likelihood. split: networks with inputs free
# of random effects are evaluated and pulled back once per node of z (#406).
struct _BVRev{A, F, P, S}
    adtype::A
    f::F                             # likelihood in x = [z; b]
    preps::P                         # preparation of f per length of b
    split::S
end

# reference point of the optimizer coordinates (x = 0 up to c̃, G̃ is the reference itself)
struct _BVRef{M <: AbstractMatrix{Float64}}
    z0::Vector{Float64}
    L0::M                         # Matrix, or Diagonal without correlations
    so::Vector{Float64}
    cs::Float64
    m::Vector{Vector{Float64}}    # mean and inverse covariance root of q(b | z0)
    Ci::Vector{Matrix{Float64}}
    B::Vector{Matrix{Float64}}    # prior precision P(z0) in the coordinates Ci (b - m)
    R0::Vector{Matrix{Float64}}   # lower triangular, R0 R0' = I - B
    η0::Vector{Vector{Float64}}   # P(z0) (μ(z0) - m)
end

struct _BVPrior
    P::Matrix{Float64}
    μ::Vector{Float64}
    hld::Float64                  # log|P| / 2
    J::Matrix{Float64}            # Jacobian of [μ; vec(P); log|P| / 2] in z[e]
end

# S antithetic joint nodes of (q(z), q(b_i | z)) with zero mean and unit variances. For
# S / 2 >= p + n_i all second moments are exact, and so are averages of quadratic functions of
# the nodes: the log joint of a linear Gaussian model with known variances.
function _bv_nodes(rng::AbstractRNG, p::Int, nb::Vector{Int}, S::Int)
    H = max(S ÷ 2, 1)
    draw(d) = _bv_hypercube(rng, Normal(), d, H)
    white(X, full) = full ? cholesky(Symmetric(X * X' ./ H)).L \ X : X ./ sqrt.(mean(abs2, X; dims = 2))
    E = white(draw(p), H >= p)
    ξ = map(nb) do n
        X = draw(n)
        joint = H >= p + n
        joint && (X .-= (X * E' ./ H) * E)
        X = white(X, joint || H >= n)
        hcat(X, -X)
    end
    return (; ε = hcat(E, -E), ξ, w = fill(fill(1 / 2H, 2H), length(nb)), point = false)
end

# d x H Latin hypercube draws with marginals `dist`: every row covers its H strata, tails included
function _bv_hypercube(rng::AbstractRNG, dist, d::Int, H::Int)
    X = zeros(d, H)
    for i in 1:d
        X[i, :] .= quantile.(dist, (randperm(rng, H) .- rand(rng, H)) ./ H)
    end
    return X
end

# q(z) = z0: nodes in the random effects only
function _bv_point_nodes(rng::AbstractRNG, p::Int, nb::Vector{Int})
    rules = Dict(n => _bv_rule(rng, n) for n in sort(unique(nb)))
    return (; ε = zeros(p, 1), ξ = [rules[n][1] for n in nb], w = [rules[n][2] for n in nb], point = true)
end

# Nodes and weights for N(0, I_n). Up to 5 dimensions symmetric rules of degree >= 5 with
# positive weights: Gauss-Hermite (5 nodes for n = 1, 3 x 3 for n = 2), else 2n axis points and
# 2^n corners (Stroud 1971). Beyond: 2n axis points in a random rotation (degree 3).
function _bv_rule(rng::AbstractRNG, n::Int)
    if n <= 2
        g = get_anisotropic_grid(fill(1, n), fill(n == 1 ? 5 : 3, n))
        return Matrix{Float64}(g.nodes), Float64.(g.signs) .* exp.(g.logweights)
    elseif n <= 5
        a, c = sqrt((n + 2) / 2), sqrt((n + 2) / (n - 2))
        ax = hcat(a .* Matrix(1.0I, n, n), -a .* Matrix(1.0I, n, n))
        co = reduce(hcat, [[isodd(j >> (i - 1)) ? c : -c for i in 1:n] for j in 0:(2^n - 1)])
        return hcat(ax, co), vcat(fill(4 / (n + 2)^2, 2n), fill(((n - 2) / (n + 2))^2 / 2^n, 2^n))
    end
    X = sqrt(n) .* Matrix(qr(randn(rng, n, n)).Q)
    return hcat(X, -X), fill(1 / 2n, 2n)
end

# log-likelihood part of a batch in x = [z[o]; b] (b: standardized u for non-Gaussian priors)
struct _BVLik{PB, I, LC}
    pb::PB
    info::I
    o::Vector{Int}
    z::Vector{Float64}
    lc::LC
end
function (f::_BVLik)(x::AbstractVector{T}) where {T}
    pb = f.pb
    no = length(f.o)
    z = Vector{T}(undef, pb.p)
    copyto!(z, f.z)
    for i in 1:no
        z[f.o[i]] = x[i]
    end
    b = x[(no + 1):end]
    try
        θu = pb.θu_of(z)
        θ_re = _symmetrize_psd_params(θu, get_fixed(get_model(pb.dm)))
        if !pb.gauss
            base = build_re_measure_from_batch(f.info, θu, pb.const_cache, pb.dm, f.lc)
            return convert(T, _transport_logintegrand(b, base, pb.dm, f.info, θ_re, pb.const_cache, f.lc) + sum(abs2, b) / 2)
        end
        ll = zero(T)
        for i in get_inds(f.info)
            lli = _loglikelihood_individual(pb.dm, i, θ_re, _build_eta_ind(pb.dm, i, f.info, b, pb.const_cache, θ_re), f.lc)
            isfinite(lli) || return convert(T, -Inf)
            ll += lli
        end
        return ll
    catch err
        _is_numeric_error(err) || rethrow()
        return convert(T, -Inf)
    end
end

# The same likelihood for reverse mode; tab: table of network values (`_XTab`) or nothing
function _bv_lik_rev(θu::ComponentArray, b, tab, info, dm::DataModel, const_cache, lc)
    θ_re = _symmetrize_psd_params(θu, get_fixed(get_model(dm)))
    rf = _batch_refree(dm, info, θ_re, lc, tab)
    T = promote_type(eltype(θu), eltype(b))
    ll = zero(T)
    for (j, i) in enumerate(get_inds(info))
        η = _build_eta_ind(dm, i, info, b, const_cache, θ_re)
        lli = _loglikelihood_individual(dm, i, θ_re, η, lc, _refree_at(rf, j, i))
        isfinite(lli) || return T(-Inf)
        ll += convert(T, lli)::T
    end
    return ll
end
# x = [θ outside the table; b; table values]
_bv_lik_split(x, nθ::Int, n::Int, tab::_XTab, info, dm, const_cache, lc) = _bv_lik_rev(
    ComponentArray(x[1:nθ], tab.axs), x[(nθ + 1):(nθ + n)], _xtab_from(tab, x, nθ + n), info, dm, const_cache, lc
)

# One gradient evaluation in reverse mode: tables per node of z (nothing: plain passes) and the
# sums of the batches' cotangents in θ and in the table values, pulled back at the end.
struct _BVTape{P}
    plans::P
    θk::Vector{Vector{Float64}}
    θb::Vector{Vector{Float64}}
    yb::Vector{Vector{Float64}}
    off::Vector{Int}
    lens::Vector{Int}
end

# value of batch k's likelihood at (z, b), gradient in b to gb, in z to gz or the tape of node j
function _bv_rev_grad!(gb, gz, tape::_BVTape, pb, k::Int, j::Int, z::Vector{Float64}, b::Vector{Float64}, wj::Float64, ω::Float64)
    DI = Optimization.OptimizationBase.DifferentiationInterface
    n, rev = length(b), pb.rev
    try
        if tape.plans === nothing
            x = vcat(z, b)
            g = similar(x)
            v, _ = DI.value_and_gradient!(rev.f, g, rev.preps[n], rev.adtype, x, DI.Constant(k), DI.Constant(pb.θu_of))
            gz .+= wj .* view(g, 1:pb.p)
            gb .= view(g, (pb.p + 1):length(g))
            return v
        end
        tab = tape.plans[j].tab
        inds = get_inds(pb.infos[k])
        at = tab.pos[inds]
        pos = zeros(Int, length(tab.pos))
        pos[inds] .= eachindex(inds)
        iy = reduce(vcat, [(tape.off[i] + 1):(tape.off[i] + tape.lens[i]) for i in at])
        nθ = length(tape.θk[j])
        x = vcat(tape.θk[j], b, tape.plans[j].y[iy])
        v, g = DI.value_and_gradient(
            _bv_lik_split, rev.split.ad, x, DI.Constant(nθ), DI.Constant(n),
            DI.Constant(_XTab(pos, tab.vals[at], tab.keep, tab.axs)), DI.Constant(pb.infos[k]),
            DI.Constant(pb.dm), DI.Constant(pb.const_cache), DI.Constant(rev.split.cache)
        )
        @views tape.θb[j] .+= (ω * wj) .* g[1:nθ]
        gb .= view(g, (nθ + 1):(nθ + n))
        @views tape.yb[j][iy] .+= (ω * wj) .* g[(nθ + n + 1):end]
        return v
    catch err
        _is_numeric_error(err) || rethrow()
        return -Inf
    end
end

# tape for the nodes Z; nothing where the split does not apply
function _bv_tape(pb, Z, ks, split::Bool)
    split || return _BVTape(nothing, Vector{Float64}[], Vector{Float64}[], Vector{Float64}[], Int[], Int[])
    s = pb.rev.split
    inds = reduce(vcat, [get_inds(pb.infos[k]) for k in ks])
    θs = [pb.θu_of(z) for z in eachcol(Z)]
    plans = [_xsplit_plan(s, θ, inds) for θ in θs]
    any(isnothing, plans) && return nothing
    plans = [pl for pl in plans]
    θk = [Vector{Float64}(ComponentArrays.getdata(θ)[pl.tab.keep]) for (θ, pl) in zip(θs, plans)]
    lens = map(_xlen, plans[1].tab.vals)
    return _BVTape(plans, θk, zero.(θk), [zeros(length(pl.y)) for pl in plans], cumsum(lens) .- lens, lens)
end

# [μ; vec(P); log|P| / 2] of a batch's Gaussian random-effect prior as a function of z[e]
struct _BVPriorVec{PB, I, LC}
    pb::PB
    info::I
    z::Vector{Float64}
    lc::LC
end
function (f::_BVPriorVec)(ze::AbstractVector{T}) where {T}
    z = Vector{T}(undef, f.pb.p)
    copyto!(z, f.z)
    for (i, j) in enumerate(f.pb.e)
        z[j] = ze[i]
    end
    base = build_re_measure_from_batch(f.info, f.pb.θu_of(z), f.pb.const_cache, f.pb.dm, f.lc)
    n = base.n_b
    L = base.L
    Li = zeros(T, n, n)     # L⁻¹
    hld = zero(T)
    for j in 1:n
        Li[j, j] = inv(L[j, j])
        hld -= log(abs(L[j, j]))
        for i in (j + 1):n
            acc = zero(T)
            for k in j:(i - 1)
                acc += L[i, k] * Li[k, j]
            end
            Li[i, j] = -acc / L[i, i]
        end
    end
    out = Vector{T}(undef, n + n * n + 1)
    for i in 1:n
        out[i] = base.μ[i]
        for j in 1:n
            acc = zero(T)
            for k in max(i, j):n
                acc += Li[k, i] * Li[k, j]
            end
            out[n + (j - 1) * n + i] = acc
        end
    end
    out[end] = hld
    return out
end

function _bv_prior(pb::_BVProblem, k::Int, z::Vector{Float64}, lc, grad::Bool)
    n = pb.nb[k]
    pb.gauss || return _BVPrior(Matrix(1.0I, n, n), zeros(n), 0.0, zeros(n + n * n + 1, 0))
    f = _BVPriorVec(pb, pb.infos[k], z, lc)
    try
        v = f(z[pb.e])
        J = grad ? ForwardDiff.jacobian(f, z[pb.e]) : zeros(0, 0)
        return _BVPrior(reshape(v[(n + 1):(n + n * n)], n, n), v[1:n], v[end], J)
    catch err
        _is_numeric_error(err) || rethrow()
        return _BVPrior(fill(NaN, n, n), fill(NaN, n), NaN, zeros(0, 0))
    end
end

# C = A B for the small dense factors below (BLAS from n = 13)
@inline function _bv_mul!(C, A, B)
    n = size(A, 1)
    n > 12 && return mul!(C, A, B)
    @inbounds for j in 1:n
        for i in 1:n
            C[i, j] = 0.0
        end
        for k in 1:n
            t = B[k, j]
            @simd for i in 1:n
                C[i, j] += A[i, k] * t
            end
        end
    end
    return C
end

# Cholesky Q = K K' and Ki = K⁻¹; returns Σ log K_jj, NaN when Q is not positive definite
function _bv_chol_inv!(Ki::Matrix{Float64}, K::Matrix{Float64}, Q::Matrix{Float64})
    n = size(Q, 1)
    ld = 0.0
    fill!(Ki, 0.0)
    if n > 16
        copyto!(K, Q)
        _, info = LinearAlgebra.LAPACK.potrf!('L', K)
        info == 0 || return NaN
        for j in 1:n
            ld += log(K[j, j])
            for i in j:n
                Ki[i, j] = K[i, j]
            end
        end
        LinearAlgebra.LAPACK.trtri!('L', 'N', Ki)
        return ld
    end
    @inbounds for j in 1:n
        d = Q[j, j]
        for k in 1:(j - 1)
            d -= K[j, k]^2
        end
        d > 0 || return NaN
        K[j, j] = sqrt(d)
        ld += log(K[j, j])
        for i in (j + 1):n
            t = Q[i, j]
            for k in 1:(j - 1)
                t -= K[i, k] * K[j, k]
            end
            K[i, j] = t / K[j, j]
        end
    end
    @inbounds for j in 1:n
        Ki[j, j] = inv(K[j, j])
        for i in (j + 1):n
            t = 0.0
            for k in j:(i - 1)
                t += K[i, k] * Ki[k, j]
            end
            Ki[i, j] = -t / K[i, i]
        end
    end
    return ld
end

# site (Λ, h, G) of batch k from its block κ = [m̃; diag R̃; lower R̃; G̃]: Λ = Ci' R R' Ci with
# R = R0 + R̃, so P(z) + a(z) Λ is positive definite for every z; q(b | z0) has mean m + Ci⁻¹ m̃
# and precision Ci' (B + R R') Ci
function _bv_site(pb::_BVProblem, ref::_BVRef, k::Int, κ)
    n = pb.nb[k]
    Ci = ref.Ci[k]
    R = copy(ref.R0[k])
    idx = 2n
    for l in 1:n
        R[l, l] += κ[n + l]
        for i in (l + 1):n
            idx += 1
            R[i, l] += κ[idx]
        end
    end
    A = R * R'
    Λ = Ci' * A * Ci
    Λ .= (Λ .+ Λ') ./ 2
    A .+= ref.B[k]
    u = κ[1:n]
    h = Ci' * (A * u) .- ref.η0[k]
    nR = _vem_nkappa(n, :dense)
    G = pb.np == 0 ? zeros(n, 0) : Ci' * reshape(κ[(nR + 1):(nR + n * pb.np)], n, pb.np)
    return (; Λ, h, G, R, A, u)
end

# Batch k: Σ_j (ℓ - KL(q(b | z_j) ‖ prior)) / M, its gradient in κ, c and every z_j. Reverse
# sweep of the site algebra: b = Q⁻¹ν + K⁻ᵀξ with Q = K K' (Cholesky adjoint: Murray 2016).
function _bv_batch(pb::_BVProblem, ref::_BVRef, nd, k::Int, κ, c, Z, Δ, a, priors, lc, grad::Bool, tape = nothing, ω::Float64 = 1.0)
    n, no, np = pb.nb[k], length(pb.o), pb.np
    ξ, wq = nd.ξ[k], nd.w[k]
    st = _bv_site(pb, ref, k, κ)
    Λ, h, G = st.Λ, st.h, st.G
    val = 0.0
    nz = size(Z, 2)
    Zb = zeros(pb.p, grad ? nz : 0)
    cb = zeros(np)
    Λb, hb, Gb = zeros(n, n), zeros(n), zeros(n, np)
    fail = (val = -Inf, gκ = Float64[], cb = cb, Zb = Zb)
    Q, K, Ki, C, T1, T2, W, Kt, Qb = (zeros(n, n) for _ in 1:9)
    ν, bm, d, Pd, νb, e, t, kv, μ = (zeros(n) for _ in 1:9)
    m = ref.m[k]
    x = zeros(no + n)
    cfg = ForwardDiff.GradientConfig(nothing, x, ForwardDiff.Chunk(x), _nl_tag(_TagLogfB(), x))
    res = ForwardDiff.DiffResults.GradientResult(x)
    for j in eachindex(wq)
        jz = nd.point ? 1 : j
        wj = wq[j]
        pr = priors[pb.cls[k], jz]
        isfinite(pr.hld) || return fail
        P, aj = pr.P, a[jz]
        μ .= pr.μ .- m      # μ, bm relative to m
        @inbounds for i in 1:n
            v = h[i]
            for r in 1:np
                v += G[i, r] * Δ[r, jz]
            end
            kv[i] = v
            v *= aj
            for l in 1:n
                v += P[i, l] * μ[l]
                Q[i, l] = P[i, l] + aj * Λ[i, l]
            end
            ν[i] = v
        end
        ld = _bv_chol_inv!(Ki, K, Q)
        isfinite(ld) || return fail
        @inbounds for l in 1:n, i in 1:n
            Kt[i, l] = Ki[l, i]
        end
        _bv_mul!(C, Kt, Ki)
        mul!(bm, C, ν)
        for i in 1:no
            x[i] = Z[pb.o[i], jz]
        end
        trPC = 0.0
        @inbounds for i in 1:n
            v = bm[i]
            for l in i:n
                v += Ki[l, i] * ξ[l, j]
            end
            x[no + i] = m[i] + v
            d[i] = bm[i] - μ[i]
            for l in 1:n
                trPC += P[l, i] * C[l, i]
            end
        end
        mul!(Pd, P, d)
        zj = Z[:, jz]
        f = _BVLik(pb, pb.infos[k], pb.o, zj, lc)
        if tape !== nothing
            gb = view(ForwardDiff.DiffResults.gradient(res), (no + 1):(no + n))
            ℓ = _bv_rev_grad!(gb, view(Zb, :, jz), tape, pb, k, jz, zj, x[(no + 1):end], wj, ω)
        elseif grad
            ForwardDiff.gradient!(res, f, x, cfg, Val(false))
            ℓ = ForwardDiff.DiffResults.value(res)
        else
            ℓ = f(x)
        end
        isfinite(ℓ) || return fail
        val += wj * (ℓ + (n - trPC - dot(d, Pd)) / 2 + pr.hld - ld)
        grad || continue
        gx = ForwardDiff.DiffResults.gradient(res)
        g = view(gx, (no + 1):(no + n))
        all(isfinite, tape === nothing ? gx : g) || return fail
        t .= g .- Pd
        mul!(νb, C, t)
        mul!(e, Ki, g)
        # W = lower triangle (half diagonal) of ξ e'
        @inbounds for l in 1:n, i in 1:n
            W[i, l] = i > l ? ξ[i, j] * e[l] : i == l ? ξ[i, j] * e[i] / 2 : 0.0
        end
        _bv_mul!(T1, W, Ki)
        _bv_mul!(T2, Kt, T1)            # K⁻ᵀ W K⁻¹
        _bv_mul!(T1, P, C)
        _bv_mul!(Qb, C, T1)             # C P C
        @inbounds for l in 1:n, i in 1:n
            T1[i, l] = (Qb[i, l] - C[i, l] - T2[i, l] - T2[l, i] - νb[i] * bm[l] - bm[i] * νb[l]) / 2
        end
        Q̄ = T1
        ab = dot(νb, kv)
        @inbounds for l in 1:n
            for i in 1:n
                ab += Q̄[i, l] * Λ[i, l]
                Λb[i, l] += wj * aj * Q̄[i, l]
            end
            hb[l] += wj * aj * νb[l]
        end
        zb = view(Zb, :, jz)
        @inbounds for r in 1:np
            δb = aj * ab * c[r]
            for i in 1:n
                δb += aj * G[i, r] * νb[i]
                Gb[i, r] += wj * aj * νb[i] * Δ[r, jz]
            end
            cb[r] += wj * aj * ab * Δ[r, jz]
            zb[pb.o[r]] += wj * δb / ref.so[r]
        end
        if tape === nothing
            @inbounds for i in 1:no
                zb[pb.o[i]] += wj * gx[i]
            end
        end
        # through the prior: P̄ = Q̄ + sym(ν̄ μ') - (C + d d') / 2, μ̄ = P (ν̄ + d)
        J = pr.J
        @inbounds for q in eachindex(pb.e)
            v = J[n + n * n + 1, q]
            for l in 1:n
                μb = 0.0
                for i in 1:n
                    μb += P[i, l] * (νb[i] + d[i])
                    v += (Q̄[i, l] + νb[i] * μ[l] - (C[i, l] + d[i] * d[l]) / 2) * J[n + (l - 1) * n + i, q]
                end
                v += μb * J[l, q]
            end
            zb[pb.e[q]] += wj * v
        end
    end
    grad || return (val = val, gκ = Float64[], cb = cb, Zb = Zb)
    # back through the site map
    Ci, R = ref.Ci[k], st.R
    hh = Ci * hb
    Ab = Ci * Λb * Ci' .+ (hh * st.u' .+ st.u * hh') ./ 2
    Rb = 2 .* (Ab * R)
    nR = _vem_nkappa(n, :dense)
    gκ = zeros(nR + n * np)
    gκ[1:n] .= st.A * hh
    for i in 1:n
        gκ[n + i] = Rb[i, i]
    end
    idx = 2n
    for l in 1:n, i in (l + 1):n
        idx += 1
        gκ[idx] = Rb[i, l]
    end
    np == 0 || (gκ[(nR + 1):end] .= vec(Ci * Gb))
    return (val = val, gκ = gκ, cb = cb, Zb = Zb)
end

# T of the scale L0 T of q(z)
_bv_scale(x, p::Int, family::Symbol) =
    family === :dense ? _vem_scale(x, p, :dense) : Diagonal(exp.(x[(p + 1):2p]))

# negative bound at x (up to the constant p/2 (1 + log 2π)); G = nothing: value only.
# ks: active batches, sc: their scale (MiniBatch). scores: per-batch gradients in z.
function _bv_fg!(G, x, pb::_BVProblem, ref::_BVRef, nd, ks, sc::Float64 = 1.0; scores = nothing)
    if G !== nothing && scores === nothing && pb.rev !== nothing && pb.rev.split !== nothing
        v = _xsplit_try(() -> __bv_fg!(G, x, pb, ref, nd, ks, sc, nothing, true), pb.rev.split)
        v === nothing || return v
    end
    return __bv_fg!(G, x, pb, ref, nd, ks, sc, scores, false)
end
function __bv_fg!(G, x, pb::_BVProblem, ref::_BVRef, nd, ks, sc::Float64, scores, split::Bool)
    p, np = pb.p, pb.np
    grad = G !== nothing
    grad && fill!(G, 0.0)
    bad() = (grad && fill!(G, NaN); Inf)
    all(isfinite, x) || return bad()
    T = _bv_scale(x, p, pb.family)
    Z = ref.z0 .+ ref.L0 * (x[1:p] .+ T * nd.ε)
    nz = size(Z, 2)
    Δ = (Z[pb.o[1:np], :] .- ref.z0[pb.o[1:np]]) ./ ref.so
    c = x[(pb.nθ - np + 1):pb.nθ] .* ref.cs
    a = [exp(sum(c[r] * Δ[r, j] for r in 1:np; init = 0.0)) for j in 1:nz]
    priors = Matrix{_BVPrior}(undef, length(pb.reps), nz)
    lps = Vector{Float64}(undef, nz)
    Zb = zeros(p, nz)
    ncl = length(pb.reps)
    _vem_foreach(ncl * nz, pb.caches) do q, lc
        j, cl = divrem(q - 1, ncl) .+ 1
        priors[cl, j] = _bv_prior(pb, pb.reps[cl], Z[:, j], lc, grad)
    end
    _vem_foreach(nz, pb.caches) do j, lc
        if grad
            r = ForwardDiff.DiffResults.GradientResult(Z[:, j])
            ForwardDiff.gradient!(r, z -> pb.glob(z, lc), Z[:, j])
            lps[j] = ForwardDiff.DiffResults.value(r)
            Zb[:, j] .= ForwardDiff.DiffResults.gradient(r) ./ nz
        else
            lps[j] = pb.glob(Z[:, j], lc)
        end
    end
    all(isfinite, lps) || return bad()
    out = Vector{Any}(undef, length(ks))
    tape = grad && pb.rev !== nothing ? _bv_tape(pb, Z, ks, split) : nothing
    split && tape === nothing && return nothing
    # reverse passes on one task: threaded Enzyme passes corrupted the heap (#375)
    _vem_foreach(length(ks), tape === nothing ? pb.caches : pb.caches[1:1]) do i, lc
        k = ks[i]
        out[i] = _bv_batch(pb, ref, nd, k, x[pb.ranges[k]], c, Z, Δ, a, priors, lc, grad, tape, sc * pb.w[k])
    end
    if split
        for j in 1:nz
            pl = tape.plans[j]
            Zb[:, j] .+= _xsplit_pullback(pb.rev.split.ad, Z[:, j], pb.θu_of, pl.calls, tape.yb[j], tape.θb[j], pl.tab.keep)
        end
    end
    total = sum(lps) / nz
    for (i, k) in enumerate(ks)
        r = out[i]::NamedTuple{(:val, :gκ, :cb, :Zb), Tuple{Float64, Vector{Float64}, Vector{Float64}, Matrix{Float64}}}
        isfinite(r.val) || return bad()
        ω = sc * pb.w[k]
        total += ω * r.val
        grad || continue
        Zb .+= ω .* r.Zb
        G[pb.ranges[k]] .= -ω .* r.gκ
        G[(pb.nθ - np + 1):pb.nθ] .-= (ω * ref.cs) .* r.cb
        scores === nothing || (scores[k] = vec(sum(r.Zb; dims = 2)))
    end
    nd.point || (total += sum(x[(p + 1):(2p)]))
    if grad
        B = ref.L0' * Zb
        G[1:p] .= .-vec(sum(B; dims = 2))
        if !nd.point
            for i in 1:p
                G[p + i] = -dot(view(B, i, :), view(nd.ε, i, :)) * T[i, i] - 1.0
            end
            if pb.family === :dense
                Tb = B * nd.ε'
                idx = 2p
                for l in 1:p, i in (l + 1):p
                    idx += 1
                    G[idx] = -Tb[i, l]
                end
            end
        end
        all(isfinite, G) || return bad()
    end
    return -(total + sum(log, diag(ref.L0)))
end

# diagonal curvature of the prior at z0, exact for independent coordinates
function _bv_prior_curvature(pb::_BVProblem, z0::Vector{Float64}; h = 1.0e-4)
    f = z -> pb.glob(z, pb.caches[1])
    dg = ForwardDiff.gradient(f, z0 .- h) .- ForwardDiff.gradient(f, z0 .+ h)
    return Diagonal([isfinite(d) ? max(d / 2h, 1.0e-6) : 1.0 for d in dg])
end

# lower Cholesky factor of the approximate posterior covariance of z at z0: BHHH information
# Σ_b w_b s_b s_b' plus the curvature of the prior. corr: the coordinates with correlations.
function _bv_theta_scale(pb::_BVProblem, z0::Vector{Float64}, scores, ks, corr)
    p, H = pb.p, _bv_prior_curvature(pb, z0)
    S = reduce(hcat, [sqrt(pb.w[k]) .* scores[k] for k in ks]; init = zeros(p, 0))
    any(corr) || return Diagonal(1 ./ sqrt.(diag(H) .+ vec(sum(abs2, S; dims = 2))))
    H = _bv_decorrelate!(H + S * S', corr)
    p > _BV_DENSE_MAX && return _bv_inv_root(H)
    E = eigen(Symmetric(H))
    return _bv_lower_root(E.vectors, max.(E.values, 1.0e-6))
end

function _bv_decorrelate!(H::Matrix{Float64}, corr)
    for i in findall(!, corr), j in axes(H, 1)
        i == j || (H[i, j] = H[j, i] = 0.0)
    end
    return H
end

# lower triangular L with L L' = H⁻¹: L = J K⁻ᵀ J for the reversal J and J H J = K K'
_bv_inv_root(H::Matrix{Float64}) = Matrix(inv(cholesky(Symmetric(H[end:-1:1, end:-1:1])).L)')[end:-1:1, end:-1:1]

# lower triangular L with positive diagonal and L L' = V diag(1 ./ λ) V', by QR: also for badly
# scaled λ, where a Cholesky factorization of the product fails
function _bv_lower_root(V::Matrix{Float64}, λ::Vector{Float64})
    R = qr(Diagonal(1 ./ sqrt.(λ)) * V').R
    return Matrix(LowerTriangular(R' * Diagonal(sign.(diag(R)))))
end

# reference with q(b_k | z0) = N(m_k, C_k C_k'), Ci = C⁻¹ (any square root of the covariance).
# R R' starts at rmin or more: R = 0 is a stationary point.
function _bv_ref(pb::_BVProblem, z0::Vector{Float64}, L0::AbstractMatrix{Float64}, m, Ci, rmin = 1.0e-4)
    pri = [_bv_prior(pb, k, z0, pb.caches[1], false) for k in pb.reps]
    B = [(C = inv(Ci[k]); (S = C' * pri[pb.cls[k]].P * C; (S .+ S') ./ 2)) for k in eachindex(Ci)]
    R0 = map(B) do S
        E = eigen(Symmetric(S))
        _bv_lower_root(E.vectors, 1 ./ max.(1 .- E.values, rmin))
    end
    so = [norm(view(L0, i, :)) for i in pb.o[1:pb.np]]
    n_all = sum((pb.w[k] * pb.nb[k] for k in eachindex(pb.nb)); init = 0.0)
    return _BVRef(
        z0, L0, so, 1 / sqrt(max(1.0, n_all / 2)), copy(m), copy(Ci), B, R0,
        [pri[cl].P * (pri[cl].μ .- m[k]) for (k, cl) in enumerate(pb.cls)]
    )
end

# q(b | z) at x in plain arrays, as kept in the result: what δ(z) and a(z) need, and the reference
# mean and site of every batch (see top)
function _bv_conditional(pb::_BVProblem, ref::_BVRef, x)
    o = pb.o[1:pb.np]
    sites = map(eachindex(pb.infos)) do k
        st = _bv_site(pb, ref, k, x[pb.ranges[k]])
        (; m = ref.m[k], st.Λ, st.h, st.G)
    end
    return (; o, z0 = ref.z0[o], ref.so, c = x[(pb.nθ - pb.np + 1):pb.nθ] .* ref.cs, sites)
end

# q(b_k | z) = N(m, Ki' Ki) with precision K K', Ki = K⁻¹; ld = log|K|, not finite where K does not
# exist. pr: the prior of the batch at z
function _bv_cond(q, k::Int, pr::_BVPrior, z::Vector{Float64})
    s, n = q.sites[k], length(q.sites[k].m)
    δ = (z[q.o] .- q.z0) ./ q.so
    a = exp(dot(q.c, δ))
    K, Ki = zeros(n, n), zeros(n, n)
    ld = _bv_chol_inv!(Ki, K, pr.P .+ a .* s.Λ)      # as in the objective
    return (; m = s.m .+ Ki' * (Ki * (pr.P * (pr.μ .- s.m) .+ a .* (s.h .+ s.G * δ))), K, Ki, ld)
end
function _bv_cond_checked(pb::_BVProblem, q, k::Int, z::Vector{Float64}, lc)
    r = _bv_cond(q, k, _bv_prior(pb, k, z, lc, false), z)
    isfinite(r.ld) || error("BayesVEM: the covariance of a random-effect batch is not finite.")
    return r
end

# standardized effects: batches of one size share the prior N(0, I)
function _bv_size_classes(nb::Vector{Int})
    reps = [findfirst(==(n), nb) for n in unique(nb)]
    return [findfirst(==(n), nb[reps]) for n in nb], reps
end

# Start values of c and G: change of each batch's expected curvature Λ and gradient h when
# z[o_r] moves by t reference sds (Stein: E[∇ℓ ξ'] C⁻¹ = E[∇²ℓ] under q)
function _bv_slopes(pb::_BVProblem, ref::_BVRef, nd, ks; t = 0.5)
    np = pb.np
    out = Vector{Any}(undef, length(ks))
    _vem_foreach(length(ks), pb.caches) do i, lc
        k = ks[i]
        n = pb.nb[k]
        ξ, wq, Ci, m = nd.ξ[k], nd.w[k], ref.Ci[k], ref.m[k]
        C = inv(Ci)
        B = m .+ C * ξ
        cfg = ForwardDiff.GradientConfig(nothing, zeros(n), ForwardDiff.Chunk(n), _nl_tag(_TagLogfB(), zeros(n)))
        function site(r)
            z = copy(ref.z0)
            r == 0 || (z[pb.o[r]] += t * ref.so[r])
            f = _BVLik(pb, pb.infos[k], Int[], z, lc)
            g = zeros(n, length(wq))
            for j in eachindex(wq)
                g[:, j] .= wq[j] .* ForwardDiff.gradient(f, B[:, j], cfg, Val(false))
            end
            S = -(g * ξ') * Ci
            return (S .+ S') ./ 2, vec(sum(g; dims = 2))
        end
        Λ0, h0 = site(0)
        D0 = C' * Λ0 * C
        num, dh = zeros(np), zeros(n, np)
        for r in 1:np
            Λ1, h1 = site(r)
            num[r] = dot(C' * (Λ1 .- Λ0) * C, D0) / t
            dh[:, r] .= (h1 .- h0) ./ t
        end
        ok = all(isfinite, D0) && all(isfinite, num) && all(isfinite, dh)
        out[i] = ok ? (; num, den = sum(abs2, D0), dh, h0, C) : (; num = zeros(np), den = 0.0, dh = zeros(n, np), h0 = zeros(n), C)
    end
    den = sum(pb.w[k] * out[i].den for (i, k) in enumerate(ks); init = 0.0)
    c = den > 0 ? sum(pb.w[k] .* out[i].num for (i, k) in enumerate(ks)) ./ den : zeros(np)
    G̃ = [out[i].C' * (out[i].dh .- out[i].h0 .* c') for i in eachindex(ks)]
    return c, G̃
end

# L0 from the curvature of the point-mass objective in z at x0. With the slopes c, G in place
# q(b | z) follows the conditional posterior to first order, so this is the curvature of the
# log marginal posterior of z. Directions without positive curvature keep the BHHH scale.
function _bv_curvature_scale(pb::_BVProblem, ref::_BVRef, nd1, x0, ks, corr; h = 0.05)
    p = pb.p
    H = zeros(p, p)
    g0, g = zeros(length(x0)), zeros(length(x0))
    isfinite(_bv_fg!(g0, x0, pb, ref, nd1, ks)) || return ref.L0
    for j in 1:p
        ok = false
        for s in (h, -h, h / 10)
            x = copy(x0)
            x[j] += s
            isfinite(_bv_fg!(g, x, pb, ref, nd1, ks)) || continue
            H[:, j] .= (g[1:p] .- g0[1:p]) ./ s
            ok = true
            break
        end
        ok || return ref.L0
    end
    # far from the optimum the BHHH curvature can be a million times too large, so small positive
    # curvature counts, but no less than that of the prior
    P = _bv_prior_curvature(pb, ref.z0)
    keep(v, w) = v > 1.0e-4 ? v : v > 0 ? max(v, dot(w, P, w)) : 1.0
    any(corr) || return Diagonal([l / sqrt(keep(H[i, i], l .* (1:p .== i))) for (i, l) in enumerate(diag(ref.L0))])
    E = eigen(Symmetric(_bv_decorrelate!((H .+ H') ./ 2, corr)))
    return ref.L0 * _bv_lower_root(E.vectors, [keep(v, ref.L0 * w) for (v, w) in zip(E.values, eachcol(E.vectors))])
end

# Stops once the last 5 iterations together gained less than _BV_GAIN_TOL. halt: the user's
# callback asked to stop, which ends the whole fit.
mutable struct _BVGainStop{F}
    user::F
    f::Vector{Float64}
    stopped::Bool
    halt::Bool
end
function (c::_BVGainStop)(st, l)
    c.user(st, l) && return c.halt = true
    push!(c.f, l)
    c.stopped = length(c.f) > 5 && c.f[end - 5] - l < _BV_GAIN_TOL
    return c.stopped
end

# Steps of a rule: constant in the first half of n iterations, then linear decrease
struct _BVDecay{R <: Optimisers.AbstractRule} <: Optimisers.AbstractRule
    rule::R
    n::Int
end
Optimisers.init(o::_BVDecay, x::AbstractArray) = (Optimisers.init(o.rule, x), 0)
function Optimisers.apply!(o::_BVDecay, (state, t), x, dx)
    state′, dx′ = Optimisers.apply!(o.rule, state, x, dx)
    return (state′, t + 1), min(1.0, 2 * (1 - t / o.n)) .* dx′
end

# One L-BFGS (or user optimizer) run from x0 on the nodes nd, or on new nodes in every step of
# an Optimisers.jl rule; mb: MiniBatch state or nothing. bounds (of the mean of q(z), with a
# diagonal L0): coordinates that leave them are put on the bound and held there.
function _bv_solve(pb::_BVProblem, ref::_BVRef, nd, x0, optimizer, okw::NamedTuple, adtype, bounds, mb = nothing, rng = nothing)
    ks = eachindex(pb.nb)
    rule = optimizer isa Optimisers.AbstractRule
    held = falses(length(x0))
    if nd.point     # no gradient: the slopes c, G enter through z - z0 only
        held[(pb.nθ - pb.np + 1):pb.nθ] .= true
        for (n, r) in zip(pb.nb, pb.ranges)
            held[(last(r) - n * pb.np + 1):last(r)] .= true
        end
    end
    function fg!(F, G, x)
        st = _minibatch_current!(mb)
        nodes = rule ? _bv_nodes(rng, pb.p, pb.nb, size(nd.ε, 2)) : nd
        v = _bv_fg!(G, x, pb, ref, nodes, st === nothing ? ks : st.selected, _minibatch_scale(st))
        G === nothing || (G[held] .= 0.0)
        return F === nothing ? nothing : v
    end
    lb, ub = fill(-Inf, length(x0)), fill(Inf, length(x0))
    if bounds !== nothing
        s = diag(ref.L0)
        lb[1:pb.p] .= (bounds.lb .- ref.z0) ./ s
        ub[1:pb.p] .= (bounds.ub .- ref.z0) ./ s
    end
    opt, active = _bounded_optimizer(optimizer, bounds !== nothing, lb, ub)
    x = clamp.(x0, lb, ub)
    if active
        G = similar(x)
        fg!(nothing, G, x)
        held .|= ((x .<= lb) .& (G .> 0)) .| ((x .>= ub) .& (G .< 0))
    end
    optf = OptimizationFunction(
        _ErasedObjective((y, _) -> fg!(0.0, nothing, y)), adtype;
        grad = _ErasedGradient((G, y, _) -> (fg!(nothing, G, y); nothing)),
        fg = _ErasedValueGradient((G, y, _) -> fg!(0.0, G, y)),
        hess = _vem_fd_hess(opt, (G, y) -> fg!(nothing, G, y)),
        hess_prototype = _hess_prototype(opt)
    )
    kw = _minibatch_solve_kwargs(okw, opt, mb, Returns(nothing))
    rule && (kw = merge((; maxiters = 1000, save_best = false), kw))
    user = get(kw, :callback, Returns(false))
    while true
        stop = _BVGainStop(user, Float64[], false, false)
        if mb === nothing && opt isa Optim.AbstractOptimizer && SciMLBase.allowscallback(opt)
            kw = merge(kw, (; callback = stop))
        end
        sol = Optimization.solve(OptimizationProblem(optf, x), opt; kw...)
        out = active ? findall(i -> !(lb[i] <= sol.u[i] <= ub[i]), eachindex(x)) : Int[]
        if stop.halt || isempty(out)
            return (; sol, ok = rule || sol.retcode == SciMLBase.ReturnCode.Success || stop.stopped, stop.halt)
        end
        held[out] .= true
        x = clamp.(sol.u, lb, ub)
    end
    return
end

# Maximum of the bound with q(z) = z. Rounds of: slopes c, G and curvature scale L0 at the
# current point, then at most 20 optimizer iterations. In these coordinates z has unit
# curvature and is decoupled from the batches to first order. L0 is the exact curvature (p
# gradients on one node) in the first round, again after `every` iterations and at the end, else
# the outer product of the scores, which is poor far from the optimum or with fewer batches than
# coordinates. Returns nothing when the objective is not finite at the start.
function _bv_start(pb::_BVProblem, z::Vector{Float64}, m, Ci, nd, corr, solve::F, maxit::Int, every::Int) where {F}
    p, np, nθ, nk = pb.p, pb.np, pb.nθ, length(pb.nb)
    ks = 1:nk
    x0 = zeros(nk == 0 ? nθ : last(pb.ranges[end]))
    scores = Vector{Vector{Float64}}(undef, nk)
    m, Ci = copy(m), copy(Ci)
    ref = _bv_ref(pb, z, any(corr) ? Matrix(1.0I, p, p) : Diagonal(ones(p)), m, Ci)
    it, itx, Lx = 0, every == typemax(Int) ? 0 : -every, nothing
    while true
        # more room to grow in the first round; in every round it would be undone every time
        rmin = it == 0 ? 0.01 : 1.0e-4
        ref = _bv_ref(pb, z, ref.L0, m, Ci, rmin)
        fill!(x0, 0.0)
        f0 = _bv_fg!(zeros(length(x0)), x0, pb, ref, nd, ks; scores = scores)
        isfinite(f0) || return nothing
        ref = _bv_ref(pb, z, Lx === nothing ? _bv_theta_scale(pb, z, scores, ks, corr) : Lx, m, Ci, rmin)
        c0, G0 = _bv_slopes(pb, ref, nd, ks)
        _bv_set_slopes!(x0, pb, ref, c0, G0)
        if it - itx >= every || (it >= maxit && p <= _BV_MAX_NODES)
            so = ref.so
            ref = _bv_ref(pb, z, _bv_curvature_scale(pb, ref, nd, x0, ks, corr), m, Ci, rmin)
            # c and G are per unit of δ, whose scale so changed
            _bv_set_slopes!(x0, pb, ref, c0 .* ref.so ./ so, [G .* (ref.so ./ so)' for G in G0])
            every > 0 && ((itx, Lx) = (it, ref.L0))
        end
        it < maxit || break
        f0 = _bv_fg!(nothing, x0, pb, ref, nd, ks)
        s = solve(ref, nd, x0, min(20, maxit - it))
        x = Vector{Float64}(s.sol.u)
        gain = f0 - _bv_fg!(nothing, x, pb, ref, nd, ks)
        it += max(_sol_iterations(s.sol), 1)
        z = ref.z0 .+ ref.L0 * x[1:p]
        q = _bv_conditional(pb, ref, x)
        _vem_foreach(nk, pb.caches) do k, lc
            r = _bv_cond_checked(pb, q, k, z, lc)
            m[k], Ci[k] = r.m, Matrix(LowerTriangular(r.K)')
        end
        (gain < 1.0e-2 || s.halt) && (maxit = it)     # one more pass sets the scales at the end point
    end
    return (; ref, m, Ci, x0, it)
end
function _bv_set_slopes!(x, pb::_BVProblem, ref::_BVRef, c, G)
    x[(pb.nθ - pb.np + 1):pb.nθ] .= c ./ ref.cs
    for k in eachindex(pb.nb)
        r = pb.ranges[k]
        x[(last(r) - pb.nb[k] * pb.np + 1):last(r)] .= vec(G[k])
    end
    return x
end

# The problem in the optimizer's coordinates for the random-effect batches `batch_infos`.
# glob: log density of z without the batches.
function _bv_problem(
        dm::DataModel, θu_of, glob, batch_infos, const_cache, caches, z0::Vector{Float64},
        free_names, axs_free, family::Symbol, adtype
    )
    p, nk = length(z0), length(batch_infos)
    infos = _concrete_batch_infos(batch_infos)
    nb = Int[get_n_b(info) for info in infos]
    w = Float64[_batch_weight(dm, get_inds(info)) for info in infos]
    θu0 = θu_of(z0)
    bases = [_vem_measure(info, θu0, const_cache, dm, caches[1]) for info in infos]
    gauss = all(b -> b isa GaussianRE, bases)
    pos = ComponentArray(collect(1:p), axs_free)
    blocks = [(n, vec(collect(getproperty(pos, n)))) for n in free_names]
    re_syms = Set{Symbol}(s for syms in values(get_re_syms(get_random(get_model(dm)))) for s in syms)
    e = gauss ? reduce(vcat, [b for (n, b) in blocks if n in re_syms]; init = Int[]) : Int[]
    # q(b | z) has slopes in the smallest blocks of the likelihood, _BV_SLOPE_MAX coordinates
    # in total
    lik_syms = gauss ? _compute_obs_fe_syms(get_model(dm)) : free_names
    lik = sort([b for (n, b) in blocks if n in lik_syms && !isempty(b)]; by = length)
    o = reduce(vcat, lik; init = Int[])
    np = nk == 0 ? 0 : sum(length(b) for (b, l) in zip(lik, cumsum(length.(lik))) if l <= _BV_SLOPE_MAX; init = 0)
    # Batches whose random-effect distributions get the same covariates share the prior. Priors that agree at some z are
    # not enough: with the mean a + b * max(0, x - c) they agree for all x below c, until c moves.
    cls, reps = collect(1:nk), Int[]
    if gauss
        used = get_re_covariate_usage(dm)
        re_names = get_laplace_cache(get_re_group_info(dm)).re_names
        seen = Dict{Any, Int}()
        for (k, info) in enumerate(infos)
            key = map(re_names, get_re_info(info)) do re, ri
                [getproperty(get_const_cov(get_individuals(dm)[i]), s) for i in get_reps(ri), s in getfield(used, re)]
            end
            cls[k] = get!(() -> (push!(reps, k); length(reps)), seen, key)
        end
    else
        reps = [findfirst(==(n), nb) for n in unique(nb)]
        cls = [findfirst(==(n), nb[reps]) for n in nb]
    end
    nθ = _vem_nkappa(p, family) + np
    ranges = UnitRange{Int}[]
    off = nθ
    for n in nb
        push!(ranges, (off + 1):(off + _vem_nkappa(n, :dense) + n * np))
        off = last(ranges[end])
    end
    rev = nothing
    if nameof(typeof(adtype)) !== :AutoForwardDiff
        _require_enzyme_backend(adtype)
        gauss || error("BayesVEM: adtype = $(nameof(typeof(adtype))) requires Gaussian (Normal/MvNormal) random effects; use the default AutoForwardDiff().")
        DI = Optimization.OptimizationBase.DifferentiationInterface
        lc = caches[1]
        f = (x, k, tf) -> _bv_lik_rev(tf(view(x, 1:p)), view(x, (p + 1):length(x)), nothing, infos[k], dm, const_cache, lc)
        preps = Dict(n => DI.prepare_gradient(f, adtype, vcat(z0, zeros(n)), DI.Constant(findfirst(==(n), nb)), DI.Constant(θu_of)) for n in unique(nb))
        rev = _BVRev(adtype, f, preps, _xsplit_setup(θu_of, dm, lc, nothing, adtype, p; const_cache))
    end
    return _BVProblem(dm, θu_of, glob, infos, const_cache, caches, p, o, e, gauss, nb, w, cls, reps, ranges, nθ, family, np, rev)
end

# Start of every q(b_k | z0): the Laplace approximation. b̂: modes for Gaussian random effects
# (natural scale), nothing for others (local mode on the standardized scale).
function _bv_batch_start(pb::_BVProblem, z0::Vector{Float64}, b̂)
    nk = length(pb.nb)
    m, Ci = Vector{Vector{Float64}}(undef, nk), Vector{Matrix{Float64}}(undef, nk)
    θu0 = pb.θu_of(z0)
    _vem_foreach(nk, pb.caches) do k, lc
        n = pb.nb[k]
        if b̂ === nothing
            κ0 = _vem_init_batch(θu0, n, :dense, pb.dm, pb.infos[k], pb.const_cache, lc)
            m[k], Ci[k] = κ0[1:n], Matrix(inv(LowerTriangular(_vem_scale(κ0, n, :dense))))
            return nothing
        end
        pr = _bv_prior(pb, k, z0, lc, false)
        U = Matrix(cholesky(Symmetric(pr.P)).U)
        # Hessian of the likelihood part by central differences of its gradient
        f = _BVLik(pb, pb.infos[k], Int[], z0, lc)
        cfg = ForwardDiff.GradientConfig(nothing, zeros(n), ForwardDiff.Chunk(n), _nl_tag(_TagLogfB(), zeros(n)))
        H = Matrix{Float64}(undef, n, n)
        for i in 1:n
            h = 1.0e-3 / sqrt(pr.P[i, i])
            bp, bm = copy(b̂[k]), copy(b̂[k])
            bp[i] += h
            bm[i] -= h
            H[:, i] .= (ForwardDiff.gradient(f, bm, cfg, Val(false)) .- ForwardDiff.gradient(f, bp, cfg, Val(false))) ./ 2h
        end
        if all(isfinite, H)
            # relative to the prior; directions of negative curvature keep the prior's
            E = eigen(Symmetric(U' \ ((H .+ H') ./ 2) / U))
            m[k], Ci[k] = copy(b̂[k]), Diagonal(sqrt.(1 .+ max.(E.values, 0.0))) * E.vectors' * U
        else
            m[k], Ci[k] = copy(pr.μ), U
        end
        return nothing
    end
    return m, Ci
end

# The start stage from z0 with its settings; b̂ as in `_bv_batch_start`
function _bv_point_fit(pb::_BVProblem, z0::Vector{Float64}, b̂, nd, optimizer, optim_kwargs::NamedTuple, adtype, bounds, corr, every::Int)
    m, Ci = _bv_batch_start(pb, z0, b̂)
    solve(ref, nd, x, n) = _bv_solve(pb, ref, nd, x, optimizer, merge(optim_kwargs, (; maxiters = n)), adtype, bounds)
    return _bv_start(pb, z0, m, Ci, nd, corr, solve, get(optim_kwargs, :maxiters, 1000), every)
end

# q(z) and the sites together from the start stage s1. S joint nodes, doubled up to Smax while
# the gradient of the bound on fresh nodes disagrees. An Optimisers.jl rule takes S new nodes per
# step; the bound and the moments then use Smax nodes.
function _bv_joint(pb::_BVProblem, s1, S::Int, Smax::Int, optimizer, optim_kwargs::NamedTuple, adtype, bounds, mb, rng::AbstractRNG)
    p, ks = pb.p, eachindex(pb.nb)
    const_h = p / 2 * (1 + log(2π))
    ref = _bv_ref(pb, s1.ref.z0, s1.ref.L0, s1.m, s1.Ci)
    G, x̂, it = zeros(length(s1.x0)), s1.x0, 0
    while true
        nd = _bv_nodes(rng, p, pb.nb, S)
        # start: the last solution, or the start stage with q(z) scaled by 1, 1/2, 1/4, ...
        x, fx = x̂, _bv_fg!(nothing, x̂, pb, ref, nd, ks)
        y, flast = copy(s1.x0), Inf
        for _ in 1:8
            fy = _bv_fg!(nothing, y, pb, ref, nd, ks)
            fy < fx && ((x, fx) = (copy(y), fy))
            isfinite(flast) && fy >= flast && break
            flast = fy
            y[(p + 1):(2p)] .-= log(2)
        end
        isfinite(fx) || error("BayesVEM: the objective is not finite at the start of the joint stage, also for a narrow q(θ). Check the start values and that they lie inside the support of the priors. If a prior is zero on a part of its parameter's scale, use $(_BV_SUPPORT_HINT).")
        s = _bv_solve(pb, ref, nd, x, optimizer, optim_kwargs, adtype, bounds, mb, rng)
        x̂ = Vector{Float64}(s.sol.u)
        it += _sol_iterations(s.sol)
        optimizer isa Optimisers.AbstractRule && (S = Smax; nd = _bv_nodes(rng, p, pb.nb, S))
        elbo = const_h - _bv_fg!(G, x̂, pb, ref, _bv_nodes(rng, p, pb.nb, S), ks)
        if bounds !== nothing       # a mean held by an active bound (L0 is diagonal)
            z, tol = ref.z0 .+ diag(ref.L0) .* x̂[1:p], 1.0e-3 .* diag(ref.L0)
            for i in 1:p
                held = G[i] > 0 ? z[i] <= bounds.lb[i] + tol[i] : z[i] >= bounds.ub[i] - tol[i]
                held && (G[i] = 0.0)
            end
        end
        # in posterior sds of z and of the log sds
        err = max(maximum(abs, view(G, 1:p)), maximum(abs, view(G, (p + 1):(2p))) / 2)
        if (isfinite(elbo) && err <= _BV_GRAD_TOL) || mb !== nothing || 2S > Smax || s.halt
            return (; ref, nd, x = x̂, s.sol, s.ok, s.halt, it, elbo, elbo_fit = const_h - _bv_fg!(nothing, x̂, pb, ref, nd, ks), err)
        end
        S *= 2
    end
    return
end

# mean and Cholesky factor of q(b) for `batches` (pos: their index in pb)
function _bv_moments(pb::_BVProblem, q, Z, batches, pos, batch_infos, θ_hat_u)
    out = Vector{NamedTuple{(:mean, :scale, :space), Tuple{Vector{Float64}, Matrix{Float64}, Symbol}}}(undef, length(batches))
    space = pb.gauss ? :natural : :standardized
    nz = size(Z, 2)
    _vem_foreach(length(batches), pb.caches) do i, lc
        info = batch_infos[batches[i]]
        n = get_n_b(info)
        if !haskey(pos, batches[i])
            κ0 = _vem_init_batch(θ_hat_u, n, :dense, pb.dm, info, pb.const_cache, lc)
            natural = _vem_measure(info, θ_hat_u, pb.const_cache, pb.dm, lc) isa GaussianRE
            out[i] = (mean = κ0[1:n], scale = Matrix(_vem_scale(κ0, n, :dense)), space = natural ? :natural : :standardized)
            return nothing
        end
        k = pos[batches[i]]
        qs = [_bv_cond_checked(pb, q, k, Z[:, j], lc) for j in 1:nz]
        mk = mean(r -> r.m, qs)
        # covariance A A' / nz with A = [C_1 ... C_nz, m_1 - mk ...]
        R = qr(hcat((r.Ki' for r in qs)..., (r.m .- mk for r in qs)...)' ./ sqrt(nz)).R
        out[i] = (mean = mk, scale = Matrix(LowerTriangular((R .* sign.(diag(R)))')), space = space)
        return nothing
    end
    return out
end

# Log density glob(z, cache) of the free fixed effects z (transformed scale) without the random
# effects: prior, Jacobian and the batches without free levels. θt0: full transformed vector, read
# at the fixed names. θu_of(z): natural scale. keep: the batches with free levels.
function _bv_density(dm::DataModel, θt0::ComponentArray, free_names, batch_infos, const_cache)
    fe = get_fixed(get_model(dm))
    priors, inv_transform = get_priors(fe), get_inverse_transform(fe)
    θt_vec, axs_full = Vector{Float64}(ComponentArrays.getdata(θt0)), getaxes(θt0)
    free_idx = _bv_free_idx(θt0, free_names)
    θu_of(z) = inv_transform(_merge_free_into_full(θt_vec, free_idx, z, axs_full))
    # levels fixed by constants_re enter as in VEM
    nb = [get_n_b(info) for info in batch_infos]
    w = [_batch_weight(dm, get_inds(info)) for info in batch_infos]
    keep = [bi for bi in eachindex(nb) if nb[bi] > 0 && !iszero(w[bi])]
    fixed_b = [
        bi for bi in eachindex(nb)
            if !iszero(w[bi]) && (nb[bi] == 0 || _vem_has_const_levels(dm, batch_infos[bi], const_cache))
    ]
    priors_free = NamedTuple{Tuple(free_names)}(Tuple(getfield(priors, n) for n in free_names))
    specs_free = [sp for sp in inv_transform.specs if sp.name in free_names]
    function glob(z, lc)
        T = eltype(z)
        try
            θt = _merge_free_into_full(θt_vec, free_idx, z, axs_full)
            θu = inv_transform(θt)
            v = zero(T)
            for sp in specs_free
                v += _block_logabsdetjac(sp, getproperty(θt, sp.name))
            end
            v += logprior(priors_free, θu)
            for bi in fixed_b
                info = batch_infos[bi]
                v += w[bi] * (
                    nb[bi] == 0 ? _laplace_logf_batch(dm, info, θu, Float64[], const_cache, lc) :
                        _const_re_prior_logf(dm, info, _symmetrize_psd_params(θu, fe), const_cache, lc)
                )
            end
            return convert(T, v)
        catch err
            _is_numeric_error(err) || rethrow()
            return convert(T, -Inf)
        end
    end
    return (; θu_of, glob, keep)
end

# Free coordinates along which the prior ends (density 0) within _BV_EDGE_SDS sds of q(z) = N(zm, Lz Lz') from its
# mean. The bound is finite only while no draw falls beyond the edge, so q shrinks until the fixed draws miss it, and
# the fresh draws often miss it, too. θu_of(z): natural scale.
# shortcut: 2 evaluations of the whole prior per coordinate, 2 to 4 s for 10^4 network weights; test whole blocks
# first if networks get much larger
function _bv_at_support_edge(fe, free_names::Vector{Symbol}, θu_of, zm, Lz)
    priors = NamedTuple{Tuple(free_names)}(get_priors(fe))
    steps = _BV_EDGE_SDS .* sqrt.(vec(sum(abs2, Lz; dims = 2)))
    at_edge = map(eachindex(zm)) do j
        any((-steps[j], steps[j])) do s
            z = setindex!(copy(zm), zm[j] + s, j)
            _mis_try(() -> logprior(priors, θu_of(z))) == -Inf
        end
    end
    return _flat_names_for_free(fe, free_names)[at_edge]
end

function _fit_model(
        dm::DataModel, method::BayesVEM, args...;
        constants::NamedTuple = NamedTuple(), constants_re::NamedTuple = NamedTuple(),
        penalty::NamedTuple = NamedTuple(), extra_objective = nothing,
        ode_args::Tuple = (), ode_kwargs::NamedTuple = NamedTuple(),
        serialization::SciMLBase.EnsembleAlgorithm = EnsembleThreads(),
        rng::AbstractRNG = _default_rng(),
        theta_0_untransformed::Union{Nothing, ComponentArray} = nothing,
        store_eb_modes::Bool = true, store_data_model::Bool = true, _float32_twin = nothing
    )
    isempty(keys(penalty)) || error("BayesVEM does not support penalty terms. Use priors instead.")
    extra_objective === nothing ||
        error("BayesVEM does not support extra_objective. Express the term through the priors.")
    t0 = time()
    vem = method.vem
    _vem_check_optimizer(vem.optimizer)
    re_names = get_re_names(get_random(get_model(dm)))
    isempty(re_names) && error("BayesVEM requires random effects. Use VI for fixed-effects models.")
    _ghq_validate_re_distributions(dm, "BayesVEM")
    fe = get_fixed(get_model(dm))
    fixed_names = get_names(fe)
    for name in keys(constants)
        name in fixed_names || error("Unknown constant parameter $(name).")
    end
    free_names = [n for n in fixed_names if !(n in keys(constants))]
    isempty(free_names) && error("BayesVEM requires at least one free fixed effect.")
    _require_all_priors(get_priors(fe), free_names, "BayesVEM")
    transform = get_transform(fe)
    constants_re = _normalize_constants_re(dm, constants_re)
    const_cache = _build_constants_cache(dm, constants_re)
    _, batch_infos, _ = _build_re_batch_infos(dm, constants_re)
    ll_caches = build_ll_cache(
        dm; ode_args = ode_args, ode_kwargs = ode_kwargs,
        serialization = serialization, force_saveat = true, _twin = _float32_twin
    )
    caches = ll_caches isa Vector ? ll_caches : [ll_caches]
    θ0_u = theta_0_untransformed === nothing ? get_θ0_untransformed(fe) : theta_0_untransformed
    θ0_u = _em_repair_start(dm, batch_infos, θ0_u, const_cache, caches[1], rng, re_names, "BayesVEM")
    _vem_warn_classes(dm, batch_infos, θ0_u, caches[1], "BayesVEM")
    θ_const_u = deepcopy(θ0_u)
    _apply_constants!(θ_const_u, constants)
    θ_const_t = transform(θ_const_u)
    θt_free = ComponentArray(NamedTuple{Tuple(free_names)}(Tuple(getproperty(θ_const_t, n) for n in free_names)))
    axs_free = getaxes(θt_free)
    (; θu_of, glob, keep) = _bv_density(dm, θ_const_t, free_names, batch_infos, const_cache)
    p = length(θt_free)
    lbz, ubz, use_bounds, θ0_init = _resolve_optim_bounds(
        fe, free_names, θt_free, vem.optimizer, vem.lb, vem.ub, constants;
        ignore_model_bounds = vem.ignore_model_bounds, method_label = "BayesVEM"
    )
    z0 = Vector{Float64}(ComponentArrays.getdata(θ0_init))
    bounds = use_bounds ? (; lb = Vector{Float64}(ComponentArrays.getdata(lbz)), ub = Vector{Float64}(ComponentArrays.getdata(ubz))) : nothing

    # scale of q(z): L0 T with L0 from the start stage; :auto and :diagonal fit a diagonal T.
    # net: network weights, corr: coordinates of z with correlations in L0
    net, pos = falses(p), ComponentArray(collect(1:p), axs_free)
    for n in free_names
        net[vec(collect(getproperty(pos, n)))] .= getproperty(get_params(fe), n) isa NNParameters
    end
    corr = method.theta_family === :dense ? trues(p) :
        method.theta_family === :auto && p <= _BV_SCALE_MAX ? .!net : falses(p)
    pb = _bv_problem(
        dm, θu_of, glob, batch_infos[keep], const_cache, caches, z0, free_names, axs_free,
        method.theta_family === :dense ? :dense : :diagonal, vem.adtype
    )
    nmax = maximum(pb.nb; init = 0)
    S = method.n_theta_draws
    S == 0 || S >= 2 * max(nmax, pb.family === :dense ? p : 0) ||
        error("BayesVEM: n_theta_draws must be at least twice the number of random effects of a batch ($nmax)$(pb.family === :dense ? " and of free fixed-effect coordinates ($p) for theta_family = :dense" : ""); got $S.")
    mb = _minibatch_state(_update_schedule(vem), length(keep), rng)
    # start stage: all batches and no Optimisers.jl rule
    rule = vem.optimizer isa Optimisers.AbstractRule
    opt1, okw = rule ? (VEM().optimizer, VEM().optim_kwargs) : (vem.optimizer, vem.optim_kwargs)
    # many coordinates: q adapts to fixed nodes, so Adam with new nodes in every step. Many
    # network weights also overfit in a long start.
    adam = 2p > _BV_MAX_NODES && pb.family === :diagonal && S == 0 && !rule && mb === nothing
    maxit = get(okw, :maxiters, 1000)
    okw1 = 2 * count(net) > _BV_MAX_NODES ? merge(okw, (; maxiters = min(maxit, 20))) : okw
    opt2, okw2 = adam ?
        (_BVDecay(Optimisers.Adam(0.1), maxit), (; maxiters = maxit, callback = get(okw, :callback, Returns(false)))) :
        (vem.optimizer, vem.optim_kwargs)
    b̂ = pb.gauss ? _compute_bstars(dm, θu_of(z0), constants_re, ll_caches, vem.ebe, rng)[1][keep] : nothing
    # enough draws for zero mean and identity covariance, if _BV_MAX_NODES allows it
    S1 = 2 * (nmax + p)
    S1 = max(_BV_NODES, S1 <= _BV_MAX_NODES || pb.family === :dense ? S1 : 2 * nmax)
    Smax = S > 0 ? S : mb === nothing ? max(_BV_MAX_NODES, S1) : S1
    S1 = S > 0 ? S : rule || adam ? max(_BV_STEP_NODES, 2 * nmax) : S1
    # exact curvature in every round of the start stage for small p, else at least p / 2 iterations
    # apart; for networks at the end only
    every = p <= _BV_DENSE_MAX ? 0 : any(net) || p > _BV_MAX_NODES ? typemax(Int) : p ÷ 2
    function fit(bnd)
        s1 = _bv_point_fit(pb, z0, b̂, _bv_point_nodes(rng, p, pb.nb), opt1, okw1, vem.adtype, bnd, bnd === nothing ? corr : falses(p), every)
        s1 === nothing && error("BayesVEM: the objective is not finite at the start. Check the start values and that they lie inside the support of the priors. If a prior is zero on a part of its parameter's scale, use $(_BV_SUPPORT_HINT).")
        s2 = _bv_joint(pb, s1, S1, Smax, opt2, okw2, vem.adtype, bnd, mb, rng)
        return s1, s2, s2.ref.z0 .+ s2.ref.L0 * s2.x[1:p]
    end
    # bounds rarely hold the estimate: without them first
    s1, s2, zm = fit(mb === nothing ? nothing : bounds)
    if bounds !== nothing && !all(bounds.lb .<= zm .<= bounds.ub)
        s1, s2, zm = fit(bounds)
    end
    Lz = s2.ref.L0 * _bv_scale(s2.x, p, pb.family)
    θ_hat_u = θu_of(zm)
    objective = -s2.elbo
    reasons = s2.halt ? ["stopped by the callback"] : String[]
    # a line search can stop at the noise of an ODE solution; the fresh gradient then decides
    s2.ok || (s2.sol.retcode == SciMLBase.ReturnCode.Failure && s2.err <= _BV_GRAD_TOL) ||
        push!(reasons, "optimizer return code $(s2.sol.retcode)")
    s2.err <= 2 * _BV_GRAD_TOL ||
        push!(reasons, "the gradient of the bound on fresh draws is $(round(s2.err; sigdigits = 2)) posterior standard deviations with $(size(s2.nd.ε, 2)) draws; $(rule || adam ? "more iterations (maxiters)" : "a larger n_theta_draws") reduces it")
    converged = isempty(reasons) && isfinite(objective)
    edge = _bv_at_support_edge(fe, free_names, θu_of, zm, Lz)
    isempty(edge) || @warn "BayesVEM: the prior of $(join(edge, ", ")) ends less than $(_BV_EDGE_SDS) standard deviations of q(θ) away from its mean. A Gaussian q(θ) cannot follow such an edge: the standard deviations of all parameters can be far too small, also in a converged fit. Use $(_BV_SUPPORT_HINT), or correct this fit with compute_uq(res; method = :importance) or MCMC(; sampler = :bayesvem)." parameters = edge
    isfinite(objective) || !isempty(edge) || _warn_nonfinite_fit(dm, θ_hat_u, "BayesVEM")
    # q(b) of every batch: the mixture over the nodes of z, matched by mean and covariance.
    # Zero-weight batches: Laplace approximation at the estimate.
    re_q = _bv_conditional(pb, s2.ref, s2.x)
    batches = findall(info -> get_n_b(info) > 0, batch_infos)
    pos = Dict(bi => k for (k, bi) in enumerate(keep))
    q_params = _bv_moments(pb, re_q, zm .+ Lz * s2.nd.ε, batches, pos, batch_infos, θ_hat_u)
    niter = s1.it + s2.it
    summary = FitSummary(objective, converged, FitParameters(transform(θ_hat_u), θ_hat_u), NamedTuple())
    diagnostics = FitDiagnostics(
        (; fit_seconds = time() - t0), (optimizer = vem.optimizer,),
        (retcode = s2.sol.retcode, iterations = niter, elbo = s2.elbo), NamedTuple()
    )
    eb_modes = store_eb_modes ? _compute_bstars(dm, θ_hat_u, constants_re, ll_caches, vem.ebe, rng)[1] : nothing
    notes = (
        elbo = s2.elbo, objective_kind = :neg_bound, family = :dense, variational_params = q_params,
        variational_batches = batches, not_converged = reasons, elbo_fit = s2.elbo_fit,
        iterations_start = s1.it, iterations_joint = s2.it, fresh_gradient = s2.err,
        theta_q = (mean = zm, scale = Lz, family = Lz isa Diagonal ? :diagonal : :dense, free_names = free_names, n_theta_draws = size(s2.nd.ε, 2)),
        re_q = re_q,
    )
    raw = hasproperty(s2.sol, :original) ? s2.sol.original : s2.sol
    result = FrequentistREResult(s2.sol, objective, niter, raw, notes, eb_modes)
    fit_kwargs = (
        constants = constants, constants_re = constants_re, penalty = penalty, ode_args = ode_args,
        ode_kwargs = ode_kwargs, serialization = serialization, rng = rng,
        theta_0_untransformed = theta_0_untransformed, store_eb_modes = store_eb_modes,
        store_data_model = store_data_model, extra_objective = extra_objective,
        fit_bounds = _fit_bounds_by_name(fe, free_names, lbz, ubz, use_bounds, vem.ignore_model_bounds),
    )
    return FitResult(
        method, result, summary, diagnostics, store_data_model ? dm : nothing, args,
        _with_data_fingerprint(fit_kwargs, dm, store_data_model)
    )
end
