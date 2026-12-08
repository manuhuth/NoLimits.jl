# nodes.jl
# Gauss-Hermite quadrature rules and Smolyak sparse-grid construction.
# All nodes are in the probabilist's convention: integrates f(z) under N(0,I).

using LinearAlgebra

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

"""
    GHQuadratureNodes{T}

Precomputed Smolyak sparse-grid quadrature rule in `dim` dimensions at
accuracy `level`.

Fields:
- `nodes`:      `(dim, R)` matrix — each column is one quadrature point z_r ∈ ℝ^dim
- `logweights`: `(R,)` vector — log|w_r| for each point (weights can be negative)
- `signs`:      `(R,)` Int8 vector — net sign (+1 or -1) of w_r

Usage: approximate ∫ f(z) N(z; 0, I) dz ≈ signed_sum_r w_r f(z_r)
where w_r = signs[r] * exp(logweights[r]).
"""
struct GHQuadratureNodes{T <: AbstractFloat}
    dim::Int
    level::Int
    nodes::Matrix{T}
    logweights::Vector{T}
    signs::Vector{Int8}
end

"""
    get_nodes(g::GHQuadratureNodes) -> Matrix

Quadrature nodes, a `dim × n_points` matrix with one node per column.
"""
@inline get_nodes(g::GHQuadratureNodes) = g.nodes

"""
    get_logweights(g::GHQuadratureNodes) -> Vector

Logarithms of the absolute quadrature weights, one per node. The sign of each weight is
given by [`get_signs`](@ref).
"""
@inline get_logweights(g::GHQuadratureNodes) = g.logweights

"""
    get_signs(g::GHQuadratureNodes) -> Vector{Int8}

Signs (`1` or `-1`) of the quadrature weights; sparse grids can have negative weights.
"""
@inline get_signs(g::GHQuadratureNodes) = g.signs

"""
    get_dimension(g::GHQuadratureNodes) -> Int

Dimension of the grid.
"""
@inline get_dimension(g::GHQuadratureNodes) = g.dim

"""
    get_level(g::GHQuadratureNodes) -> Int

Accuracy level of the grid.
"""
@inline get_level(g::GHQuadratureNodes) = g.level

# Single validator for every public sparse-grid entry point, so an invalid pair fails
# here instead of as an AssertionError/InexactError deep in the construction.
function _check_ghq_dim_level(dim, level)
    (dim isa Integer && dim >= 1) ||
        throw(ArgumentError("Gauss-Hermite quadrature dimension must be an integer ≥ 1. Got: $(repr(dim))"))
    (level isa Integer && level >= 1) ||
        throw(ArgumentError("Gauss-Hermite quadrature level must be an integer ≥ 1. Got: $(repr(level))"))
    return nothing
end

# ---------------------------------------------------------------------------
# 1D Gauss-Hermite rule (probabilist's convention)
# ---------------------------------------------------------------------------

"""
    _gh_rule(n::Int) -> (nodes::Vector{Float64}, logweights::Vector{Float64})

Compute `n`-point Gauss-Hermite quadrature in the probabilist's convention: nodes
are the Jacobi matrix eigenvalues (Golub-Welsch), log-weights come from the
Christoffel function, so they stay finite for every node.

Convention: ∫ f(x) N(x; 0, 1) dx ≈ Σ exp(logweights[k]) * f(nodes[k])
Weights sum to 1.0 exactly (log weights sum to log(1) = 0 approximately).

For n=1: single node at 0, weight 1.0.
"""
function _gh_rule(n::Int)
    if n == 1
        return [0.0], [0.0]  # node=0, logweight=log(1)=0
    end

    # Nodes: eigenvalues of the Jacobi matrix of the probabilist's Hermite polynomials.
    J = SymTridiagonal(zeros(n), [sqrt(Float64(i)) for i in 1:(n - 1)])
    x = sort(eigvals(J))
    # Exact antisymmetry: the middle node of an odd rule is exactly 0, so the Smolyak
    # deduplication merges the zero node shared by rules of different orders.
    x = (x .- reverse(x)) ./ 2
    # Weights from the Christoffel function, not from eigenvectors: the first eigenvector
    # component of an outer node is below the eigensolver's accuracy and comes back as 0
    # from n = 54 on (log-weight -Inf, node dropped).
    lw = [_gh_logweight(xk, n) for xk in x]
    m = maximum(lw)
    lw .-= m + log(sum(v -> exp(v - m), lw))
    return x, lw
end

# log w = -log Σ_{j<n} p_j(x)², p_j the orthonormal probabilist's Hermite polynomials,
# rescaled on the fly so that large |x| and n cannot overflow.
function _gh_logweight(x::Float64, n::Int)
    p_prev, p, s, logscale = 0.0, 1.0, 1.0, 0.0
    for j in 1:(n - 1)
        p_prev, p = p, (x * p - sqrt(Float64(j - 1)) * p_prev) / sqrt(Float64(j))
        s += p^2
        if abs(p) > 1.0e100
            p_prev *= 1.0e-100
            p *= 1.0e-100
            s *= 1.0e-200
            logscale += 100 * log(10.0)
        end
    end
    return -(log(s) + 2 * logscale)
end

# Population mean of a RE prior: FOCE's frozen dispersion point, the `eta = :mean` plug-in
# and `predict(re_mode = :population)`. Distributions defines no `mean` for LogitNormal or
# MvLogitNormal; a fixed Gauss-Hermite rule keeps it a smooth function of the parameters,
# identical for Dual inputs. ponytail: 40 nodes, relative error 3e-8 at σ = 2, 1e-4 at
# σ = 4, 4e-3 at σ = 8; use more nodes for large σ if such logit-scale spreads matter.
# Rules are tabulated: building one inside a differentiated call gives NaN under Enzyme (#603).
const _LOGITNORMAL_MEAN_RULES = [_gh_rule(n) for n in 1:40]

_foce_re_mean(d) = _re_mean(d)

function _foce_re_mean(d::LogitNormal)
    μ, σ = Distributions.params(d)
    x, lw = _LOGITNORMAL_MEAN_RULES[40]
    return sum(exp(lw[k]) * logistic(μ + σ * x[k]) for k in eachindex(x))
end

# Tensor rule over the d Gaussian coordinates. Its weights are positive, so the mean lies
# inside the simplex. ponytail: n^d nodes with n from a 4000-node budget (5 to 40 per axis);
# use a sparse grid if simplex REs with many components appear.
function _foce_re_mean(d::Distributions.MvLogitNormal)
    μ, Σ = Distributions.params(d)
    L = cholesky(Σ).L
    k = length(μ)
    x, lw = _LOGITNORMAL_MEAN_RULES[clamp(floor(Int, 4000^(1 / k)), 5, 40)]
    acc = zeros(promote_type(eltype(μ), eltype(L)), k + 1)
    z = zeros(k)
    for I in CartesianIndices(ntuple(_ -> length(x), k))
        w = 0.0
        for j in 1:k
            z[j] = x[I[j]]
            w += lw[I[j]]
        end
        acc .+= exp(w) .* _alr_inverse(μ .+ L * z)
    end
    return acc
end

# ---------------------------------------------------------------------------
# Multi-index enumeration
# ---------------------------------------------------------------------------

# Enumerate all multi-indices α ∈ Z_{≥1}^dim with |α|₁ ≤ q_max (in-place).
function _enumerate_multiindices!(
        result::Vector{Vector{Int}}, dim::Int, q_max::Int,
        current::Vector{Int}, current_sum::Int
    )
    if length(current) == dim
        push!(result, copy(current))
        return
    end
    remaining = dim - length(current)
    max_here = q_max - current_sum - (remaining - 1)   # leave at least 1 for each remaining
    for αi in 1:max_here
        push!(current, αi)
        _enumerate_multiindices!(result, dim, q_max, current, current_sum + αi)
        pop!(current)
    end
    return
end

function _smolyak_multiindices(dim::Int, level::Int)
    q_max = dim + level - 1
    result = Vector{Vector{Int}}()
    _enumerate_multiindices!(result, dim, q_max, Int[], 0)
    return result
end

# ---------------------------------------------------------------------------
# Smolyak sparse-grid construction
# ---------------------------------------------------------------------------

"""
    build_sparse_grid(dim::Int, level::Int, fine = Int[]) -> GHQuadratureNodes{Float64}

Build the Smolyak sparse-grid quadrature rule in `dim` dimensions at accuracy
`level` using Gauss-Hermite 1D rules (probabilist's convention).

The rule approximates:
    ∫ f(z) N(z; 0, I_dim) dz ≈ Σ_r signs[r] * exp(logweights[r]) * f(nodes[:,r])

The 1D rule with index `k` has `k` nodes. In the coordinates `fine` it has `4k - 3` nodes
(one such coordinate) or `2k - 1` nodes (several).

Duplicate nodes (which arise from the Smolyak tensor-product construction) are
merged by summing their signed weights. Near-zero combined weights (|w| < eps)
are discarded.
"""
function build_sparse_grid(dim_::Integer, level_::Integer, fine::AbstractVector{Int} = Int[])
    _check_ghq_dim_level(dim_, level_)
    dim = Int(dim_)
    level = Int(level_)

    q_max = dim + level - 1

    step = length(fine) == 1 ? 4 : 2
    order(d, k) = d in fine ? step * (k - 1) + 1 : k

    # Precompute 1D GH rules for all orders in use
    max_order = isempty(fine) ? level : step * (level - 1) + 1
    rules_nodes = Vector{Vector{Float64}}(undef, max_order)
    rules_lw = Vector{Vector{Float64}}(undef, max_order)
    for k in 1:max_order
        rules_nodes[k], rules_lw[k] = _gh_rule(k)
    end

    # Storage for assembled points
    all_nodes = Vector{Vector{Float64}}()
    all_lw = Vector{Float64}()
    all_signs = Vector{Int8}()

    for α in _smolyak_multiindices(dim, level)
        q = sum(α)
        exp_ = (q_max - q)
        coeff = (iseven(exp_) ? 1 : -1) * binomial(dim - 1, q_max - q)
        coeff == 0 && continue

        coeff_sign = coeff > 0 ? Int8(1) : Int8(-1)
        log_abs_c = log(abs(coeff))

        # Number of points in this tensor product
        ns = [order(d, α[d]) for d in 1:dim]
        n_pts = prod(ns)

        # Iterate over tensor-product indices via mixed-radix counting
        for flat_idx in 0:(n_pts - 1)
            # Decompose flat_idx into per-dimension indices
            node_val = Vector{Float64}(undef, dim)
            lw_sum = log_abs_c
            net_sign = coeff_sign
            rem = flat_idx
            for d in 1:dim
                ki = rem % ns[d] + 1
                rem = rem ÷ ns[d]
                nd = rules_nodes[ns[d]][ki]
                lw_d = rules_lw[ns[d]][ki]
                node_val[d] = nd
                lw_sum += lw_d
                # weights are always positive (GH weights > 0), sign unaffected
            end
            push!(all_nodes, node_val)
            push!(all_lw, lw_sum)
            push!(all_signs, net_sign)
        end
    end

    R = length(all_lw)
    nodes_mat = Matrix{Float64}(undef, dim, R)
    for r in 1:R
        nodes_mat[:, r] = all_nodes[r]
    end

    # ── Deduplication ────────────────────────────────────────────────────────
    # Sort indices lexicographically by node coordinate.
    perm = sortperm(1:R, by = r -> nodes_mat[:, r])

    dedup_nodes = Vector{Vector{Float64}}()
    dedup_lw = Vector{Float64}()
    dedup_signs = Vector{Int8}()

    r = 1
    while r <= R
        # Find the end of the run of identical nodes.
        run_end = r
        while run_end + 1 <= R && nodes_mat[:, perm[run_end + 1]] == nodes_mat[:, perm[r]]
            run_end += 1
        end

        # Combine the run's signed weights in LOG space. Exponentiating first loses the
        # outer nodes of a high-order rule twice over: 1-D Gauss-Hermite log-weights run to
        # about -z^2 (~ -400 at |z| ~ 20), so `exp` underflows to 0, and an absolute
        # `> eps()` cutoff then discarded whatever survived. Both truncated the domain,
        # which matters because the adaptive-quadrature logcorrection adds +||z||^2/2 and
        # cancels exactly the Gaussian damping — a 1e-16 weight there still contributes
        # O(1). The weights are carried as logs for precisely this reason.
        idx = @view perm[r:run_end]
        lw_run = [all_lw[i] for i in idx]
        sg_run = [all_signs[i] for i in idx]
        lw_combined, sign_combined = signed_logsumexp(lw_run, sg_run)
        # Keep unless the terms cancel to rounding level relative to the largest of them.
        if isfinite(lw_combined) && lw_combined > maximum(lw_run) + log(8 * eps(Float64))
            push!(dedup_nodes, copy(nodes_mat[:, perm[r]]))
            push!(dedup_lw, lw_combined)
            push!(dedup_signs, sign_combined)
        end

        r = run_end + 1
    end

    R_new = length(dedup_lw)
    out_mat = Matrix{Float64}(undef, dim, R_new)
    for r in 1:R_new
        out_mat[:, r] = dedup_nodes[r]
    end

    return GHQuadratureNodes{Float64}(dim, level, out_mat, dedup_lw, dedup_signs)
end

# ---------------------------------------------------------------------------
# Global cache
# ---------------------------------------------------------------------------

const _SPARSEGRID_CACHE = _SharedCache{Tuple{Int, Int}, GHQuadratureNodes{Float64}}()
const _FINEGRID_CACHE = _SharedCache{Tuple{Int, Int, Vector{Int}}, GHQuadratureNodes{Float64}}()

"""
    get_sparse_grid(dim::Int, level::Int) -> GHQuadratureNodes{Float64}

Return the Smolyak sparse-grid for the given `dim` and `level`, building and
caching it on first call. Safe to call concurrently from several tasks or threads.
The returned grid is shared with every other caller and must not be mutated.
"""
function get_sparse_grid(dim::Integer, level::Integer)
    _check_ghq_dim_level(dim, level)
    key = (Int(dim), Int(level))
    return _cache_get!(() -> build_sparse_grid(key...), _SPARSEGRID_CACHE, key)
end
get_sparse_grid(dim::Int, level::Int, fine::Vector{Int}) =
    _cache_get!(() -> build_sparse_grid(dim, level, fine), _FINEGRID_CACHE, (dim, level, fine))

"""
    ghq_points_bound(dim::Int, level::Int) -> Float64

Upper bound on the number of points of the Smolyak sparse grid for `dim`
dimensions at accuracy `level`, computed in O(dim * level^2) WITHOUT building
the grid (`n_ghq_points` builds it, which is exactly what explodes for large
`dim`). The bound is the pre-deduplication point count, as a `Float64` because
it overflows `Int` for large batches.
"""
function ghq_points_bound(dim::Integer, level::Integer)
    _check_ghq_dim_level(dim, level)
    # f[j+1] = Σ over multi-indices α ∈ {1,…}^d with |α| = d + j of Π α_i,
    # since the order-k 1-D rule contributes k nodes. Recurse over dimensions.
    f = [Float64(1 + j) for j in 0:(level - 1)]
    for _ in 2:dim
        f = [sum(Float64(1 + e) * f[j - e + 1] for e in 0:j) for j in 0:(level - 1)]
    end
    # Only |α| ≥ q_max - dim + 1 has a non-zero Smolyak coefficient (`build_sparse_grid`
    # skips the rest); for dim = 1 this is the single level-point rule.
    return sum(f[(max(0, level - dim) + 1):level])
end

"""
    n_ghq_points(dim::Int, level::Int) -> Int

Return the number of quadrature points (after deduplication) in the Smolyak
sparse grid for `dim` dimensions at accuracy `level`.

Useful for checking grid size before fitting:
    n_ghq_points(5, 3)  # after deduplication
"""
function n_ghq_points(dim::Integer, level::Integer)
    _check_ghq_dim_level(dim, level)
    return size(get_sparse_grid(dim, level).nodes, 2)
end

# ---------------------------------------------------------------------------
# Tensor product of sparse grids (for anisotropic quadrature)
# ---------------------------------------------------------------------------

"""
    build_tensor_product_grid(grids) -> GHQuadratureNodes{Float64}

Build the tensor product of two or more sparse-grid rules.  The resulting rule
integrates the same class of functions as the individual rules in independent
subspaces:

    ∫ f(z) N(z₁; 0, I_{d₁}) N(z₂; 0, I_{d₂}) dz₁ dz₂
    ≈ Σ_{r₁,r₂} (w₁_r₁ · w₂_r₂) f([z₁_r₁; z₂_r₂])

The resulting `GHQuadratureNodes.level` is set to `0` (sentinel: product grid,
no single accuracy level).  The `dim` field is the sum of all input dimensions.

Use this to build anisotropic grids with different accuracy levels per
RE group: `build_tensor_product_grid([get_sparse_grid(d₁,l₁), get_sparse_grid(d₂,l₂)])`.
"""
function build_tensor_product_grid(grids::AbstractVector{<:GHQuadratureNodes{T}}) where {T}
    isempty(grids) && error("build_tensor_product_grid: at least one grid required")
    length(grids) == 1 && return grids[1]
    result = grids[1]
    for k in 2:length(grids)
        result = _tensor_product_two(result, grids[k])
    end
    return result
end

function _tensor_product_two(sg1::GHQuadratureNodes{T}, sg2::GHQuadratureNodes{T}) where {T}
    R1 = size(sg1.nodes, 2)
    R2 = size(sg2.nodes, 2)
    R = R1 * R2
    d1 = sg1.dim
    d2 = sg2.dim
    d = d1 + d2

    nodes_out = Matrix{T}(undef, d, R)
    logweights_out = Vector{T}(undef, R)
    signs_out = Vector{Int8}(undef, R)

    r = 0
    @inbounds for r2 in 1:R2, r1 in 1:R1
        r += 1
        nodes_out[1:d1, r] = sg1.nodes[:, r1]
        nodes_out[(d1 + 1):d, r] = sg2.nodes[:, r2]
        logweights_out[r] = sg1.logweights[r1] + sg2.logweights[r2]
        signs_out[r] = sg1.signs[r1] * sg2.signs[r2]
    end

    # level=0 is the sentinel for "product grid" (no single Smolyak level)
    return GHQuadratureNodes{T}(d, 0, nodes_out, logweights_out, signs_out)
end

# ---------------------------------------------------------------------------
# Anisotropic grid cache
# ---------------------------------------------------------------------------

# Key: (dims, levels) — dims[k] = RE-group dimension, levels[k] = GH level for that group
const _ANISOTROPIC_CACHE = _SharedCache{
    Tuple{Vector{Int}, Vector{Int}}, GHQuadratureNodes{Float64},
}()

"""
    get_anisotropic_grid(dims::Vector{Int}, levels::Vector{Int}) -> GHQuadratureNodes{Float64}

Return (building and caching on first call) the tensor-product sparse grid
for a batch with multiple RE groups, each with its own dimension and accuracy
level.

- `dims[k]`   : dimension (number of free RE parameters) of the k-th RE group
- `levels[k]` : Smolyak accuracy level for the k-th RE group

The returned grid is the tensor product of `get_sparse_grid(dims[k], levels[k])`
for k = 1,...,length(dims). Safe to call concurrently; the returned grid is shared and
must not be mutated.
"""
function get_anisotropic_grid(dims::Vector{Int}, levels::Vector{Int})
    (length(dims) == length(levels) && !isempty(dims)) ||
        throw(ArgumentError("get_anisotropic_grid: `dims` and `levels` must be non-empty and of equal length. Got $(length(dims)) and $(length(levels))."))
    for (d, l) in zip(dims, levels)
        _check_ghq_dim_level(d, l)
    end
    # Lookup with the caller's vectors (hashing does not retain the key); defensive
    # copies are only needed when INSERTING, so the cached-lookup fast path — taken
    # once per batch per objective evaluation — is allocation-free.
    return _cache_get!(_ANISOTROPIC_CACHE, (dims, levels); store_key = k -> map(copy, k)) do
        build_tensor_product_grid([get_sparse_grid(d, l) for (d, l) in zip(dims, levels)])
    end
end
