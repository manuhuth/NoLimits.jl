export ContinuousTimeDiscreteStatesHMM

using Distributions, Random
import Distributions: pdf, logpdf, rand, mean, var, median, quantile, cdf, params
import ForwardDiff

function _ct_hmm_validate_mode(mode::Symbol)
    return mode in (:auto, :expv, :pathsum) ||
        error("Invalid CT-HMM propagation mode $(mode). Use one of :auto, :expv, :pathsum.")
end

function _ct_hmm_adjacency(transition_matrix::AbstractMatrix{<:Real}; atol::Real = 1.0e-12)
    n_states = size(transition_matrix, 1)
    adj = [Int[] for _ in 1:n_states]
    for i in 1:n_states
        for j in 1:n_states
            i == j && continue
            transition_matrix[i, j] > atol && push!(adj[i], j)
        end
    end
    return adj
end

function _ct_hmm_topological_order(adj::Vector{Vector{Int}})
    n = length(adj)
    indeg = zeros(Int, n)
    for i in 1:n
        for j in adj[i]
            indeg[j] += 1
        end
    end
    order = Vector{Int}(undef, n)
    queue = Int[]
    for i in 1:n
        indeg[i] == 0 && push!(queue, i)
    end
    head = 1
    k = 1
    while head <= length(queue)
        v = queue[head]
        head += 1
        order[k] = v
        k += 1
        for u in adj[v]
            indeg[u] -= 1
            indeg[u] == 0 && push!(queue, u)
        end
    end
    return (k == n + 1) ? order : nothing
end

# Filters decide once per generator: :auto on a cyclic graph always falls through to :expv,
# and the uniformization stopping rule may start at the graph's reach depth.
function _ct_hmm_resolve_mode(Q, mode::Symbol)
    adj = _ct_hmm_adjacency(Q; atol = 0.0)
    cyclic = mode === :auto && _ct_hmm_topological_order(adj) === nothing
    return (cyclic ? :expv : mode), _ct_hmm_reach_depth(adj)
end

# Longest shortest path of the transition graph (BFS from every state). After that many
# uniformization terms every state reachable from the start already has positive mass.
function _ct_hmm_reach_depth(adj::Vector{Vector{Int}})
    n = length(adj)
    d = 1
    dist = Vector{Int}(undef, n)
    queue = Vector{Int}(undef, n)
    for s in 1:n
        fill!(dist, -1)
        dist[s] = 0
        queue[1] = s
        h, tl = 1, 1
        while h <= tl
            v = queue[h]
            h += 1
            for u in adj[v]
                dist[u] < 0 || continue
                dist[u] = dist[v] + 1
                d = max(d, dist[u])
                tl += 1
                queue[tl] = u
            end
        end
    end
    return d
end

function _ct_hmm_probabilities_pathsum_dag(
        transition_matrix::AbstractMatrix{<:Real},
        initial_p::AbstractVector{<:Real},
        Δt::Real;
        atol::Real = 0.0,
        explicit::Bool = false,
        adjoint::Bool = false
    )
    n_states = size(transition_matrix, 1)
    adj = _ct_hmm_adjacency(transition_matrix; atol = atol)
    order = _ct_hmm_topological_order(adj)
    order === nothing && return nothing

    # parents[j] = all i with edge i -> j
    parents = [Int[] for _ in 1:n_states]
    for i in 1:n_states
        for j in adj[i]
            push!(parents[j], i)
        end
    end

    λ = [-transition_matrix[i, i] for i in 1:n_states]
    Tprob = promote_type(eltype(transition_matrix), eltype(initial_p), typeof(Δt))
    C = zeros(Tprob, n_states, n_states) # row j: coefficients for exp(-λ[r] t)
    eps_tol = Tprob(atol)
    # The n-th derivative of the 1/d terms below loses about n!·eps/gap^(n+1), n the number of
    # nested Dual levels. Explicit :pathsum throws below the gap, so it accepts the loss for a
    # gradient and more of it for the Hessian of a marginal likelihood (four levels, one of which
    # `_hmm_ct_adjoint_values` takes off).
    n_ad = _dual_depth(Tprob)
    min_gap = explicit && n_ad + adjoint < 4 ? 1.0e-4 :
        max(1.0e-4, (factorial(n_ad) * eps() / (explicit ? 1.0e-4 : 1.0e-10))^(1 / (n_ad + 1)))

    # Solve lower-triangular-in-topological-order coefficient system:
    # p_j(t) = sum_r C[j,r] exp(-λ_r t)
    for j in order
        row_sum = zero(Tprob)
        for r in 1:n_states
            if r == j
                continue
            end
            rhs = zero(Tprob)
            for i in parents[j]
                rhs += transition_matrix[i, j] * C[i, r]
            end
            d = λ[j] - λ[r]
            # relative gate: for nearly equal rates the 1/d terms cancel catastrophically
            λmax = max(abs(λ[j]), abs(λ[r]))
            if abs(d) <= max(eps_tol, min_gap * λmax)
                # Explicit :pathsum drops a negligible resonance term (relative floor, so
                # rescaling time does not change the result); :auto hands it to expv.
                _ct_hmm_negligible(rhs, λ[j], λ[r], explicit ? 1.0e-10 : 0.0, atol) || return nothing
                C[j, r] = zero(Tprob)
            else
                C[j, r] = rhs / d
            end
            row_sum += C[j, r]
        end
        C[j, j] = initial_p[j] - row_sum
    end

    p = zeros(Tprob, n_states)
    for j in 1:n_states
        s = zero(Tprob)
        for r in 1:n_states
            s += C[j, r] * exp(-λ[r] * Δt)
        end
        p[j] = s
    end
    # The alternating sum loses digits when |p_j| is small against its terms (short gaps,
    # close rates). `:auto` then switches to the matrix exponential; explicit `:pathsum`
    # throws rather than return the inaccurate vector (#508).
    δt = _ct_hmm_primal(Δt)
    for j in 1:n_states
        s_abs = 0.0
        for r in 1:n_states
            s_abs += abs(_ct_hmm_primal(C[j, r])) * exp(-_ct_hmm_primal(λ[r]) * δt)
        end
        n_states * eps(Float64) * s_abs <= _CT_HMM_PATHSUM_RTOL * abs(_ct_hmm_primal(p[j])) && continue
        explicit || return nothing
        # Not an ArgumentError/DomainError: the likelihood would score those -Inf and a fit
        # would silently avoid the region instead of stopping.
        error(
            "propagation_mode = :pathsum is ill-conditioned for this generator at Δt = $(δt): " *
                "the round-off bound of the path sum for state $(j) exceeds $(_CT_HMM_PATHSUM_RTOL) " *
                "times its probability (short gaps or nearly equal exit rates make the alternating " *
                "sum cancel). Use propagation_mode = :auto, which switches to the matrix exponential " *
                "(:expv) in this case, or :expv."
        )
    end
    return p ./ sum(p)
end

# When spectral_gap(Q) * Δt exceeds this threshold, exp(Q Δt) v ≈ stationary distribution
# to within ~1e-12 for all ergodic Q.  The spectral gap (smallest |non-zero eigenvalue| of Q)
# governs convergence; using max_exit_rate was incorrect for Q matrices with disparate rates
# (e.g. funnel topologies) where the gap can be orders of magnitude smaller than max_exit.
# eigvals has no ForwardDiff Dual method, so the gate and the gap are computed on the
# primal values (`_ct_hmm_primal`); the stationary solve stays generic and carries the
# derivatives.
const _CT_HMM_EQUIL_THRESHOLD = 200.0

# Largest accepted round-off bound of the path sum, relative to each state probability:
# `n·eps·Σ_r |C[j,r]| exp(-λ_r Δt) <= 1e-8 |p_j|` for every state j.
const _CT_HMM_PATHSUM_RTOL = 1.0e-8

# Strip ForwardDiff Duals down to the primal real value (identity for plain reals).
# Recursive: nested AD — e.g. a ForwardDiff Hessian over the random effects inside
# GHQuadrature / Laplace / get_marginal_likelihood — produces Dual{T1, Dual{T2, Float64}},
# and stripping only one layer handed a Dual matrix to `eigvals` (MethodError eigvals!).
@inline _ct_hmm_primal(x::Real) = x
@inline _ct_hmm_primal(x::ForwardDiff.Dual) = _ct_hmm_primal(ForwardDiff.value(x))

# Largest magnitude among the value and the partials of every level.
@inline _ct_hmm_absmax(x::Real) = abs(x)
@inline _ct_hmm_absmax(x::ForwardDiff.Dual) =
    max(_ct_hmm_absmax(ForwardDiff.value(x)), maximum(_ct_hmm_absmax, ForwardDiff.partials(x); init = 0.0))

# Whether x is negligible next to the rates a and b, in value and, since a term that is zero only
# in value still has derivatives, together with its partials.
_ct_hmm_negligible(x, a, b, rtol, atol) = all((abs ∘ _ct_hmm_primal, _ct_hmm_absmax)) do f
    f(x) <= max(atol, rtol * max(f(a), f(b)))
end

# Returns the spectral gap of Q: slowest decay rate -Re(λ) over non-zero eigenvalues
# (|λ| overstates the decay of complex pairs, e.g. for cyclic generators).
# Operates on the primal Float64 values so it works for both plain floats and Dual arrays.
# The gap is a structural property of Q; the Dual (gradient) parts are irrelevant for
# determining whether the system has reached equilibrium.
# Only called for irreducible Q, which has exactly one zero eigenvalue: that one is dropped
# by position, since an absolute cut-off also drops genuine slow modes.
function _ct_hmm_spectral_gap(Q::AbstractMatrix)
    Q_float = map(_ct_hmm_primal, Q)
    λs = eigvals(Q_float)
    length(λs) <= 1 && return Inf
    k0 = argmin(abs.(λs))
    return minimum(-real(λs[k]) for k in eachindex(λs) if k != k0)
end

# Strong connectivity of the rate graph. Only then is the stationary distribution unique and
# the long-time limit of exp(QᵀΔt)p0 independent of p0.
function _ct_hmm_irreducible(Q::AbstractMatrix)
    n = size(Q, 1)
    for reverse_edges in (false, true)
        seen = falses(n)
        seen[1] = true
        stack = [1]
        while !isempty(stack)
            i = pop!(stack)
            for j in 1:n
                (seen[j] || j == i) && continue
                q = reverse_edges ? Q[j, i] : Q[i, j]
                if _ct_hmm_primal(q) > 0
                    seen[j] = true
                    push!(stack, j)
                end
            end
        end
        all(seen) || return false
    end
    return true
end

# Stationary distribution when exp(QᵀΔt)p0 has relaxed to it, otherwise `nothing`.
function _ct_hmm_equilibrium(Q::AbstractMatrix, Δt::Real, max_exit_dt::Real)
    max_exit_dt > _CT_HMM_EQUIL_THRESHOLD || return nothing
    _ct_hmm_irreducible(Q) || return nothing
    _ct_hmm_spectral_gap(Q) * _ct_hmm_primal(Δt) > _CT_HMM_EQUIL_THRESHOLD || return nothing
    return _ct_hmm_stationary(Q)
end

# Stationary distribution of an irreducible Q by the elimination of Grassmann, Taksar and
# Heyman (1985). It uses the off-diagonal rates only and no subtraction, so every entry is
# positive and accurate relative to itself; a linear solve returned negative values for
# entries around 1e-17. Plain loops: no LAPACK (Enzyme).
function _ct_hmm_stationary(Q::AbstractMatrix{T}) where {T}
    n = size(Q, 1)
    A = Matrix{T}(Q)
    for k in n:-1:2
        s = zero(T)
        for j in 1:(k - 1)
            s += A[k, j]
        end
        for i in 1:(k - 1)
            A[i, k] /= s
        end
        for j in 1:(k - 1), i in 1:(k - 1)
            A[i, j] += A[i, k] * A[k, j]
        end
    end
    π = ones(T, n)
    for k in 2:n
        π[k] = zero(T)
        for i in 1:(k - 1)
            π[k] += π[i] * A[i, k]
        end
    end
    return π ./ sum(π)
end

# exp(QᵀΔt) p0 by uniformization: with q the largest exit rate and P = I + Q/q (a stochastic
# matrix), exp(QᵀΔt) p0 = Σ_k Poisson(k; qΔt) (Pᵀ)^k p0. All terms are nonnegative, so every
# entry is nonnegative and accurate relative to itself. The truncated Taylor series of
# `expv` is accurate relative to the norm of the vector only and returned negative or zero
# values for entries far below it (#556). q and the stopping rule use primal values.
function _ct_hmm_uniformization(Q::AbstractMatrix, p0::AbstractVector, Δt::Real; kmin::Int = size(Q, 1))
    n = size(Q, 1)
    δt = float(_ct_hmm_primal(Δt))
    q = float(maximum(i -> -_ct_hmm_primal(Q[i, i]), 1:n))
    # No transitions: any q > 0 is valid, and qΔt = 1 keeps the derivatives.
    q > 0 || (q = δt > 0 ? inv(δt) : one(δt))
    qt = q * Δt
    x = q * δt
    T = promote_type(eltype(Q), eltype(p0), typeof(qt))
    P = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        P[i, j] = Q[i, j] / q + (i == j)
    end
    v = Vector{T}(p0)
    vnext = similar(v)
    w = exp(-qt)
    p = w .* v
    k = 0
    @inbounds while true
        k += 1
        for j in 1:n
            s = zero(T)
            @simd for i in 1:n
                s += P[i, j] * v[i]
            end
            vnext[j] = s
        end
        v, vnext = vnext, v
        w *= qt / k
        for j in 1:n
            p[j] += w * v[j]
        end
        # Every reachable state is positive after kmin terms. Stop when the remaining
        # Poisson mass, times (k + 1)² for first and second derivatives, is below eps times
        # the smallest positive entry (an absolute bound would lose the small entries).
        (k >= kmin && k + 2 > x) || continue
        tail = _ct_hmm_primal(w) * x / (k + 1) / (1 - x / (k + 2))
        pmin = minimum(pj -> (pv = _ct_hmm_primal(pj); pv > 0 ? pv : Inf), p)
        tail * (k + 1)^2 > eps(Float64) * pmin || break   # also stops on NaN
    end
    return p
end

# exp(M) of M = QΔt (row = start state) by uniformization on the whole matrix; the stopping rule
# of `_ct_hmm_uniformization` applied to the smallest positive entry, and squaring for fast rates.
# Without subtractions a transition that is impossible keeps probability 0. Padé leaves values
# around 1e-17 there, which a filter in log space and the reverse passes take for real.
# `generator = false`: M is not a generator, so the rows of exp(M) do not sum to 1.
function _ct_hmm_exp(M::AbstractMatrix{T}, kmin::Int = size(M, 1); generator::Bool = true) where {T}
    _nl_within_enzyme(nothing) && return _matexp_pade(M)   # uniformization is untested there
    n = size(M, 1)
    q = float(maximum(i -> -_ct_hmm_primal(M[i, i]), 1:n))
    isfinite(q) || return fill(convert(T, NaN), n, n)
    q > 0 || (q = 1.0)
    squarings = q > 4 ? ceil(Int, log2(q / 4)) : 0
    x = q / 2.0^squarings
    P = Matrix{T}(M ./ q)
    for i in 1:n
        P[i, i] += 1
    end
    V = Matrix{T}(I, n, n)
    W = similar(V)
    w = exp(-x)
    E = w .* V
    k = 0
    while true
        k += 1
        mul!(W, V, P)
        V, W = W, V
        w *= x / k
        E .+= w .* V
        (k >= kmin && k + 2 > x) || continue
        tail = w * x / (k + 1) / (1 - x / (k + 2))
        emin = minimum(e -> (ev = _ct_hmm_primal(e); ev > 0 ? ev : Inf), E)
        tail * (k + 1)^2 > eps(Float64) * emin || break
    end
    for _ in 1:squarings
        generator && (E ./= sum(E; dims = 2))   # else rounding errors double in every step
        E = E * E
    end
    return E
end

# Propagators for the forward filters: a Δt that repeats at least K/2 times (Float64, in the
# uniformization regime) gets exp(QΔt) once; the steps then cost one mat-vec each.
# ponytail: K/2 is a rough break-even from a benchmark (1.7–2.8× at T = 50, K = 10–50).
function _ct_hmm_step_propagators(Q::AbstractMatrix, Δts::Vector{Float64}, mode::Symbol, kmin::Int)
    props = Dict{Float64, Matrix{Float64}}()
    (Q isa Matrix{Float64} && mode === :expv && !_nl_within_enzyme(nothing) && all(isfinite, Q)) || return props
    K = size(Q, 1)
    max_exit = maximum(i -> -Q[i, i], 1:K)
    counts = Dict{Float64, Int}()
    for Δt in Δts
        counts[Δt] = get(counts, Δt, 0) + 1
    end
    for (Δt, c) in counts
        (c >= max(2, K ÷ 2) && max_exit * Δt <= _CT_HMM_EQUIL_THRESHOLD) || continue
        props[Δt] = _ct_hmm_exp(Q .* Δt, kmin)
    end
    return props
end

# `expv` takes a number of Taylor substeps proportional to ‖QΔt‖, so extreme rates made a
# single propagation run for minutes (#371). Past the equilibrium threshold (and when the
# stationary shortcut does not apply) use exp(QΔt) with squaring, whose cost grows with
# log2‖QΔt‖. Below the threshold uniformization is used, except under
# Enzyme, which keeps the Padé path of #539 (uniformization is untested there).
function _ct_hmm_expv(Q::AbstractMatrix, p0::AbstractVector, Δt::Real, max_exit_dt::Real; kmin::Int = size(Q, 1))
    (isfinite(max_exit_dt) && all(x -> isfinite(_ct_hmm_primal(x)), Q)) || throw(
        DomainError(max_exit_dt, "CT-HMM propagation needs finite rates × Δt.")
    )
    (max_exit_dt > _CT_HMM_EQUIL_THRESHOLD || _nl_within_enzyme(nothing)) ||
        return _ct_hmm_uniformization(Q, p0, Δt; kmin = kmin)
    n = size(Q, 1)
    E = _ct_hmm_exp([Q[i, j] * Δt for i in 1:n, j in 1:n], kmin)   # Enzyme fails on Q .* Δt here
    p = zeros(promote_type(eltype(E), eltype(p0)), n)
    @inbounds for j in 1:n, i in 1:n
        p[j] += E[i, j] * p0[i]
    end
    p = max.(p, 0)
    return p ./ sum(p)
end

function _ct_hmm_probabilities_hidden_states(
        transition_matrix::AbstractMatrix{<:Real},
        initial_p::AbstractVector{<:Real},
        Δt::Real;
        mode::Symbol = :auto,
        atol::Real = 0.0,
        kmin::Int = size(transition_matrix, 1),
        adjoint::Bool = false
    )
    _ct_hmm_validate_mode(mode)

    if mode == :expv
        # Equilibrium shortcut: when spectral_gap(Q) × Δt >> 1, exp(Q Δt) v → stationary.
        # Gate on max_exit first (free) to avoid the eigvals call in the common case.
        # For ForwardDiff Dual inputs, _ct_hmm_spectral_gap strips to primal Float64 values;
        # _ct_hmm_stationary is generic and works for Dual.
        max_exit = maximum(-_ct_hmm_primal.(diag(transition_matrix)))
        max_exit_dt = max_exit * _ct_hmm_primal(Δt)
        π = _ct_hmm_equilibrium(transition_matrix, Δt, max_exit_dt)
        π !== nothing && return π
        return _ct_hmm_expv(transition_matrix, initial_p, Δt, max_exit_dt; kmin = kmin)
    end

    if mode == :pathsum || mode == :auto
        p = _ct_hmm_probabilities_pathsum_dag(
            transition_matrix, initial_p, Δt; atol = atol, explicit = mode == :pathsum, adjoint = adjoint
        )
        if p !== nothing
            return p
        end
        if mode == :pathsum
            error(
                "propagation_mode=:pathsum requested but path-sum is not applicable " *
                    "(cyclic graph or numerically degenerate exit rates)."
            )
        end
    end

    # :auto fell through (cyclic graph or ill-conditioned path sum) — apply equilibrium
    # shortcut before expv
    max_exit = maximum(-_ct_hmm_primal.(diag(transition_matrix)))
    max_exit_dt = max_exit * _ct_hmm_primal(Δt)
    π = _ct_hmm_equilibrium(transition_matrix, Δt, max_exit_dt)
    π !== nothing && return π

    return _ct_hmm_expv(transition_matrix, initial_p, Δt, max_exit_dt; kmin = kmin)
end

"""
    ContinuousTimeDiscreteStatesHMM(transition_matrix, emission_dists, initial_dist, Δt)
    <: Distribution{Univariate, S}

A continuous-time Hidden Markov Model (HMM) with a finite number of hidden states and
continuous or discrete emission distributions.

The value support `S` is inferred from the emissions: `Discrete` when every emission is
discrete, `Continuous` otherwise (including mixed emissions).

State propagation is performed via the matrix exponential `exp(Q·Δt)` where `Q` is the
rate matrix (`transition_matrix`), evaluated by uniformization (a sum of nonnegative
terms). When the largest exit rate times `Δt` exceeds 200, the stationary distribution is
used if `Q` is ergodic and its spectral gap times `Δt` also exceeds 200; otherwise
`exp(Q·Δt)` is formed by scaling and squaring, so extreme rates stay cheap. On the matrix-exponential path,
non-finite rates throw a `DomainError`.
Implements the `Distributions.jl` interface.

# Arguments
- `transition_matrix::AbstractMatrix{<:Real}`: rate matrix (generator) of shape
  `(n_states, n_states)`. Off-diagonal entries must be non-negative; each row must sum
  to zero within `1e-8` times its largest absolute entry.
- `emission_dists`: tuple or vector of `n_states` emission distributions (a vector
  compiles faster for many states).
- `initial_dist::Distributions.Categorical`: prior over hidden states at the previous
  observation time.
- `Δt::Real`: time elapsed since the previous observation.

# Keyword Arguments
- `propagation_mode::Symbol = :auto`: `:expv` (matrix exponential, any generator),
  `:pathsum` (path sum over the transition graph, acyclic generators only) or `:auto`
  (path sum when the generator is acyclic and the sum is well conditioned, otherwise the
  matrix exponential). The path sum is an alternating sum of exponentials that cancels for
  short gaps or nearly equal exit rates. It counts as ill-conditioned when its round-off
  bound exceeds `1e-8` times a state probability; an explicit `:pathsum` then throws an
  error that also stops a fit (use `:auto` or `:expv`). It also throws for cyclic
  generators. Derivatives lose their digits earlier, so for them `:auto` also takes the matrix
  exponential at close exit rates.
"""
struct ContinuousTimeDiscreteStatesHMM{
        M <: AbstractMatrix{<:Real},
        E <: _HMMEmissions,
        D <: Distributions.Categorical,
        T <: Real,
        S <: ValueSupport,
    } <: Distribution{Univariate, S}
    n_states::Int
    transition_matrix::M
    emission_dists::E
    initial_dist::D
    Δt::T
    propagation_mode::Symbol
end

# Field-for-field rebuild used by the per-row filter helpers; `S` is not inferable from
# the fields, so it is resolved here from the emission types.
function ContinuousTimeDiscreteStatesHMM(
        n_states::Int,
        transition_matrix::AbstractMatrix{<:Real},
        emission_dists::_HMMEmissions,
        initial_dist::Distributions.Categorical,
        Δt::Real,
        propagation_mode::Symbol
    )
    return ContinuousTimeDiscreteStatesHMM{
        typeof(transition_matrix), typeof(emission_dists), typeof(initial_dist),
        typeof(Δt), _hmm_support(emission_dists),
    }(n_states, transition_matrix, emission_dists, initial_dist, Δt, propagation_mode)
end

function ContinuousTimeDiscreteStatesHMM(
        transition_matrix::AbstractMatrix{<:Real},
        emission_dists::_HMMEmissions,
        initial_dist::Distributions.Categorical,
        Δt::Real;
        propagation_mode::Symbol = :auto
    )
    _ct_hmm_validate_mode(propagation_mode)
    n_states = _hmm_check_state_dims(
        transition_matrix, length(emission_dists), length(initial_dist.p)
    )
    isfinite(Δt) ||
        error("Δt must be finite for a continuous-time Markov model; got $(Δt). Check the time column for NaN or Inf values.")
    Δt >= 0 ||
        error("Δt must be nonnegative for a continuous-time Markov model; got $(Δt). Check that observation times are sorted within each individual.")
    _hmm_check_once(_hmm_check_generator_matrix, _HMM_LAST_GENERATOR, transition_matrix)
    return ContinuousTimeDiscreteStatesHMM(
        n_states, transition_matrix, emission_dists, initial_dist, Δt, propagation_mode
    )
end

# _ct_hmm_probabilities_hidden_states propagates with the transposed rate matrix
# internally (state probabilities are a row vector times exp(Q·Δt)).
function probabilities_hidden_states(hmm::ContinuousTimeDiscreteStatesHMM)
    return _ct_hmm_probabilities_hidden_states(
        hmm.transition_matrix, hmm.initial_dist.p, hmm.Δt; mode = hmm.propagation_mode
    )
end

"""
    posterior_hidden_states(hmm::ContinuousTimeDiscreteStatesHMM, y::Real)

Compute the posterior probability distribution of hidden states given observation `y`.

Returns a vector of probabilities `p` where `p[s]` is `P(State = s | Y = y)`.

Uses Bayes' rule: `P(S | Y) ∝ P(Y | S) * P(S)`
"""
function posterior_hidden_states(hmm::ContinuousTimeDiscreteStatesHMM, y::Real)
    # Per-state weighting/normalization fused into tuples (bit-identical op
    # order); the matrix-exponential propagation inside
    # `probabilities_hidden_states` remains the dominant cost.
    p_hidden = probabilities_hidden_states(hmm)
    dists = hmm.emission_dists
    pt = _hmm_probs_tuple(p_hidden, dists)
    lw = map((pi, d) -> _hmm_log(pi) + _outcome_logpdf(d, y), pt, dists)
    return _hmm_posterior_from_logs(lw, _hmm_logsumexp(lw), pt)
end

function Distributions.pdf(hmm::ContinuousTimeDiscreteStatesHMM, y::Real)
    p_hidden = probabilities_hidden_states(hmm)
    p_obs = pdf.(hmm.emission_dists, Ref(y))
    return sum(p_hidden .* p_obs)
end

function Distributions.logpdf(hmm::ContinuousTimeDiscreteStatesHMM, y::Real)
    # Tuple-fused per-state terms (see posterior_hidden_states) — bit-identical.
    p_hidden = probabilities_hidden_states(hmm)
    dists = hmm.emission_dists
    pt = _hmm_probs_tuple(p_hidden, dists)
    xs = map((pi, d) -> _hmm_log(pi) + _outcome_logpdf(d, y), pt, dists)
    return _hmm_logsumexp(xs)
end

# Combined accessor sharing the single `exp(QΔt)` propagation (the dominant per-row
# cost) between the likelihood and the posterior. Reuses the EXACT per-state ops of
# `logpdf` and `posterior_hidden_states` above, so the returned pair is bit-identical
# to calling them separately.
function _hmm_logpdf_and_posterior(hmm::ContinuousTimeDiscreteStatesHMM, y::Real)
    p_hidden = probabilities_hidden_states(hmm)
    dists = hmm.emission_dists
    pt = _hmm_probs_tuple(p_hidden, dists)
    ls = map(d -> _outcome_logpdf(d, y), dists)
    lw = map((pi, l) -> _hmm_log(pi) + l, pt, ls)
    lp = _hmm_logsumexp(lw)
    return lp, _hmm_posterior_from_logs(lw, lp, pt), p_hidden, map(_primal, ls)   # the last two for `_hmm_lost`
end

function Distributions.rand(rng::AbstractRNG, hmm::ContinuousTimeDiscreteStatesHMM)
    p_hidden = probabilities_hidden_states(hmm)
    state = rand(rng, Categorical(p_hidden))
    return rand(rng, hmm.emission_dists[state])
end

function Distributions.mean(hmm::ContinuousTimeDiscreteStatesHMM)
    p_hidden = probabilities_hidden_states(hmm)
    emission_means = mean.(hmm.emission_dists)
    return sum(p_hidden .* emission_means)
end

function Distributions.var(hmm::ContinuousTimeDiscreteStatesHMM)
    p_hidden = probabilities_hidden_states(hmm)
    μ = mean(hmm)
    emission_means = mean.(hmm.emission_dists)
    emission_vars = var.(hmm.emission_dists)
    # Law of total variance: Var[Y] = E[Var[Y|S]] + Var[E[Y|S]]
    return sum(p_hidden .* emission_vars) + sum(p_hidden .* (emission_means .- μ) .^ 2)
end

function Distributions.cdf(hmm::ContinuousTimeDiscreteStatesHMM, y::Real)
    p_hidden = probabilities_hidden_states(hmm)
    return sum(p_hidden .* cdf.(hmm.emission_dists, Ref(y)))
end

function Distributions.quantile(hmm::ContinuousTimeDiscreteStatesHMM, p::Real)
    return _hmm_mixture_quantile(hmm, p)
end

Distributions.median(hmm::ContinuousTimeDiscreteStatesHMM) = quantile(hmm, 0.5)

function Distributions.params(hmm::ContinuousTimeDiscreteStatesHMM)
    return (hmm.transition_matrix, hmm.emission_dists, hmm.initial_dist, hmm.Δt)
end

Base.length(hmm::ContinuousTimeDiscreteStatesHMM) = 1


# Continuous-time version of the cached adjoint: row t propagates with the existing
# primal routine, q = exp(QᵀΔt_t) v. Reverse pass: v̄ = E ū with E = exp(QΔt) (cached
# per Δt), Ē_Δt += v ūᵀ, and once per distinct Δt: Q̄ += Δt · L(Δt Qᵀ, Ē_Δt), with L the
# Fréchet derivative of exp (block-matrix formula). Value-level results are cached
# across ForwardDiff chunks like the discrete-time ones.
function _hmm_ct_adjoint_values(
        v0::AbstractVector, Q::AbstractMatrix, Δts::Vector{Float64}, mode::Symbol,
        Ev::AbstractMatrix, observed::AbstractVector{Bool}, ::Type{T}
    ) where {Tg, V, N, T <: ForwardDiff.Dual{Tg, V, N}}
    n = length(Δts)
    K = length(v0)
    key = V[]
    sizehint!(key, K + K * K + n + K * count(observed))
    for i in 1:K
        push!(key, _adj_val(v0[i], T))
    end
    for j in 1:K, i in 1:K
        push!(key, _adj_val(Q[i, j], T))
    end
    append!(key, Δts)
    for t in 1:n
        observed[t] || continue
        for k in 1:K
            push!(key, Ev[k, t])
        end
    end
    # Q without partials of this level (Laplace's η-Hessian): no adjoint of Q, and its exponentials in its own type
    Qη = eltype(Q) <: ForwardDiff.Dual{Tg} ? nothing : float.(Q)
    run() = _hmm_ct_filter_values(key, n, K, mode, observed, V, Qη)
    (_HMM_ADJ_CACHE_ON[] && V <: AbstractFloat) || return run()
    shape = vcat(-K, n, hash(mode) % Int, Qη === nothing, Int.(observed))
    h, res = _hmm_adj_lookup(key, shape)
    res === nothing || return res
    return _hmm_adj_store!(h, key, shape, run())
end

function _hmm_ct_filter_values(x::Vector{V}, n::Int, K::Int, mode::Symbol, observed, ::Type{V}, Qη = nothing) where {V}
    Qp = Qη === nothing ? reshape(x[(K + 1):(K + K * K)], K, K) : Qη
    Δts = Float64[_ct_hmm_primal(x[K + K * K + t]) for t in 1:n]
    eoff = Vector{Int}(undef, n)
    o = K + K * K + n
    for t in 1:n
        eoff[t] = o
        observed[t] && (o += K)
    end
    vs = Matrix{V}(undef, K, n + 1)
    qs = Matrix{V}(undef, K, n)
    vs[:, 1] .= view(x, 1:K)
    ll = zero(V)
    lw = Vector{V}(undef, K)
    Ebar = zeros(V, K, n)
    mode, kmin = _ct_hmm_resolve_mode(Qp, mode)
    props = _ct_hmm_step_propagators(Qp, Δts, mode, kmin)
    lost = _hmm_floor(V)
    @inbounds for t in 1:n
        E = get(props, Δts[t], nothing)
        if E === nothing
            qs[:, t] .= _ct_hmm_probabilities_hidden_states(
                Qp, view(vs, :, t), Δts[t]; mode = mode, kmin = kmin, adjoint = true
            )
        else
            mul!(view(qs, :, t), transpose(E), view(vs, :, t))
        end
        if observed[t]
            for k in 1:K
                lw[k] = _hmm_log(qs[k, t]) + x[eoff[t] + k]
            end
            L = _hmm_logsumexp(lw)
            isfinite(L) || (lost = Inf; break)
            lost = _hmm_lost(lost, view(qs, :, t), view(x, eoff[t] .+ (1:K)), L)
            ll += L
            for k in 1:K
                vs[k, t + 1] = lw[k] - L > -700.0 ? exp(lw[k] - L) : zero(V)
            end
        else
            vs[:, t + 1] .= view(qs, :, t)
        end
    end
    inlog = lost > _hmm_lost_max(V)
    expm = Dict{Float64, Matrix{eltype(Qp)}}()
    Ebars = Dict{Float64, Matrix{V}}()
    vbar = zeros(V, K)
    ubar = Vector{V}(undef, K)
    if inlog
        for Δt in unique(Δts)
            expm[Δt], Ebars[Δt] = _ct_hmm_exp(Qp .* Δt, kmin), zeros(V, K, K)
        end
        ll, vbar, Ebar = _hmm_log_filter(
            view(x, 1:K), (t, i, j) -> expm[Δts[t]][i, j], (k, t) -> x[eoff[t] + k], observed, V,
            (t, i, j, w) -> (Ebars[Δts[t]][i, j] += w)
        )
        isfinite(ll) || return (ll, vbar, zeros(V, K, K), Ebar)
    end
    @inbounds for t in (inlog ? 0 : n):-1:1
        if observed[t]
            c = zero(V)
            for m in 1:K
                c += vbar[m] * vs[m, t + 1]
            end
            for k in 1:K
                lwbar = vs[k, t + 1] * (one(V) + vbar[k] - c)
                Ebar[k, t] = lwbar
                ubar[k] = iszero(_primal(qs[k, t])) ? zero(V) : _hmm_div(lwbar, qs[k, t])
            end
        else
            ubar .= vbar
        end
        Δt = Δts[t]
        E = get!(() -> _ct_hmm_exp(Qp .* Δt, kmin), expm, Δt)
        Eb = get!(() -> zeros(V, K, K), Ebars, Δt)
        for j in 1:K, i in 1:K
            Eb[i, j] += vs[i, t] * ubar[j]
        end
        for i in 1:K
            a = zero(V)
            for j in 1:K
                a += E[i, j] * ubar[j]
            end
            vbar[i] = a
        end
    end
    Qbar = zeros(V, K, K)
    Qη === nothing || return (ll, vbar, Qbar, Ebar)
    for (Δt, Eb) in Ebars
        At = permutedims(Qp) .* Δt
        # The adjoint of a step from a state that cannot be left can be huge. Unscaled it sets the
        # norm of `M`, and with it the number of squarings, and rounding destroys the other entries.
        c = max(1.0, maximum(x -> abs(_ct_hmm_primal(x)), Eb))
        M = [At (Eb ./ c); zeros(V, K, K) At]
        Qbar .+= (Δt * c) .* view(_ct_hmm_exp(M, 2kmin + 1; generator = false), 1:K, (K + 1):(2K))
    end
    return (ll, vbar, Qbar, Ebar)
end

# Forward filter only (Float64 log-likelihood) for a shared generator and per-row Δt.
function _hmm_ct_forward_ll(
        v0::AbstractVector, Q::AbstractMatrix, Δts::Vector{Float64}, mode::Symbol,
        Ev::AbstractMatrix, observed::AbstractVector{Bool}
    )
    K = length(v0)
    v = Vector{Float64}(v0)
    lw = similar(v)
    ll, lost = 0.0, _hmm_floor(Float64)
    mode, kmin = _ct_hmm_resolve_mode(Q, mode)
    props = _ct_hmm_step_propagators(Q, Δts, mode, kmin)
    inlog() = begin
        E = Dict(Δt => _ct_hmm_exp(Q .* Δt, kmin) for Δt in unique(Δts))
        _hmm_log_filter(v0, (t, i, j) -> E[Δts[t]][i, j], (k, t) -> Ev[k, t], observed, Float64)[1]
    end
    for t in eachindex(Δts)
        E = get(props, Δts[t], nothing)
        u = E === nothing ? _ct_hmm_probabilities_hidden_states(Q, v, Δts[t]; mode = mode, kmin = kmin) : transpose(E) * v
        _hmm_forward_step!(v, u, lw, Ev, t, observed[t]) || return inlog()
        observed[t] || continue
        lost = _hmm_lost(lost, u, view(Ev, :, t), lw[1])
        ll += lw[1]
    end
    return lost > _hmm_lost_max(Float64) ? inlog() : ll
end
