using Test
using NoLimits
using ComponentArrays
using LinearAlgebra
using Distributions
using ForwardDiff
using Random

# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------
function _rand_spd(n, rng)
    M = randn(rng, n, n)
    return Matrix(Symmetric(M * M' + 0.5I))
end

# ---------------------------------------------------------------------------
# 1. Constructor tests
# ---------------------------------------------------------------------------
@testset "RealLiePSDMatrix construction" begin
    @testset "from full matrix" begin
        Σ = [4.0 -1.3; -1.3 1.75]
        p = RealLiePSDMatrix(
            Σ; name = :Ω, eigenvalue_lower = 1.0e-3,
            eigenvalue_upper = 1.0e3, calculate_se = true
        )
        @test p.name == :Ω
        @test p.scale == :lie
        @test p.prior isa Priorless
        @test p.calculate_se == true
        @test p.value == Σ
        @test p.eigenvalue_lower == [1.0e-3, 1.0e-3]
        @test p.eigenvalue_upper == [1.0e3, 1.0e3]

        near_symmetric = copy(Σ)
        near_symmetric[1, 2] += 1.0e-14
        @test RealLiePSDMatrix(near_symmetric).value == (near_symmetric + near_symmetric') / 2
    end

    @testset "scalar bounds broadcast; vector bounds honored" begin
        p1 = RealLiePSDMatrix([2.0 0.0; 0.0 3.0]; eigenvalue_lower = 0.1)
        @test p1.eigenvalue_lower == [0.1, 0.1]
        @test p1.eigenvalue_upper == [Inf, Inf]
        p2 = RealLiePSDMatrix(
            [2.0 0.0; 0.0 3.0]; eigenvalue_lower = [0.1, 0.2],
            eigenvalue_upper = [10.0, 20.0]
        )
        @test p2.eigenvalue_lower == [0.1, 0.2]
        @test p2.eigenvalue_upper == [10.0, 20.0]
    end

    @testset "from (log_eigenvalues, angles)" begin
        p = RealLiePSDMatrix(; log_eigenvalues = [0.0, 0.7], angles = [0.3], name = :Ω)
        @test size(p.value) == (2, 2)
        @test issymmetric(p.value)
        @test minimum(eigen(Symmetric(p.value)).values) > 0
        # Recovering (λ, α) and re-expanding reproduces the same matrix.
        t = liepsd_forward(p.value)
        @test isapprox(liepsd_inverse(t), p.value; atol = 1.0e-10)
    end

    @testset "n = 1 edge (no angles)" begin
        p = RealLiePSDMatrix(reshape([2.5], 1, 1))
        @test size(p.value) == (1, 1)
        p2 = RealLiePSDMatrix(; log_eigenvalues = [log(2.5)], angles = Float64[])
        @test isapprox(p2.value[1, 1], 2.5; atol = 1.0e-12)
    end

    @testset "invalid inputs error" begin
        @test_throws ErrorException RealLiePSDMatrix([1.0 2.0; 0.0 1.0])   # not PSD
        @test_throws ErrorException RealLiePSDMatrix([1.0 0.0 0.0; 0.0 1.0 0.0])  # non-square
        @test_throws ErrorException RealLiePSDMatrix(
            [1.0 0.0; 0.0 1.0];
            scale = :cholesky
        )                                            # wrong scale
        @test_throws ErrorException RealLiePSDMatrix(
            [1.0 0.0; 0.0 1.0];
            eigenvalue_lower = -1.0
        )                                      # negative lower
        @test_throws ErrorException RealLiePSDMatrix(
            [1.0 0.0; 0.0 1.0];
            eigenvalue_lower = 5.0, eigenvalue_upper = 1.0
        )               # lower > upper
        @test_throws ErrorException RealLiePSDMatrix(;
            log_eigenvalues = [0.0, 0.0],
            angles = [0.1, 0.2]
        )                                         # wrong angle count
    end
end

# ---------------------------------------------------------------------------
# 2. Transform round-trip: liepsd_inverse ∘ liepsd_forward ≈ id
# ---------------------------------------------------------------------------
@testset "RealLiePSDMatrix transform round-trip" begin
    rng = MersenneTwister(20200525)

    @testset "diagonal (α = 0)" begin
        Σ = [2.0 0.0; 0.0 3.0]
        t = liepsd_forward(Σ)
        @test t[3] == 0.0                       # single angle is zero
        @test isapprox(t[1:2], log.([2.0, 3.0]) ./ 2; atol = 1.0e-14)
        @test isapprox(liepsd_inverse(t), Σ; atol = 1.0e-14)
    end

    @testset "thesis example (Fig. 5.6)" begin
        Σ = [3.25 -1.3; -1.3 1.75]
        t = liepsd_forward(Σ)
        @test isapprox(liepsd_inverse(t), Σ; atol = 1.0e-12)
        # Eigenvalues are ≈ 1 and 4 (thesis Fig. 5.6 rounds them), so μ ≈ log([1, 4]) / 2.
        @test isapprox(sort(exp.(2 .* t[1:2])), sort(eigen(Symmetric(Σ)).values); atol = 1.0e-10)
        @test isapprox(sort(exp.(2 .* t[1:2])), [1.0, 4.0]; atol = 1.0e-2)
    end

    @testset "random SPD, n = 2..5 (non-diagonal, det-fix branch)" begin
        for n in 2:5
            for _ in 1:5
                Σ = _rand_spd(n, rng)
                t = liepsd_forward(Σ)
                @test length(t) == n * (n + 1) ÷ 2
                @test isapprox(liepsd_inverse(t), Σ; atol = 1.0e-8)
                @test issymmetric(liepsd_inverse(t))
            end
        end
    end
end

@testset "RealLiePSDMatrix forward eigenpair order by dimension" begin
    rng = Xoshiro(42)
    for n in 2:5, _ in 1:3
        Σ = _rand_spd(n, rng)
        t = liepsd_forward(Σ)
        @test isapprox(liepsd_inverse(t), Σ; rtol = 1.0e-10)
        α = t[(n + 1):end]
        @test det(exp(NoLimits._lie_antisym(α, n))) ≈ 1.0
        g = ForwardDiff.gradient(x -> sum(abs2, liepsd_inverse(x)), t)
        @test all(isfinite, g)
    end

    Σ2 = [1.0 0.01; 0.01 0.1]
    t = liepsd_forward(Σ2)
    # exact eigenvalues ≈ 1.00011 and 0.09989, by dimension (eigen sorts ascending)
    @test isapprox(t[1:2], log.(reverse(eigvals(Symmetric(Σ2)))) ./ 2; atol = 1.0e-12)
    @test isapprox(t[1], log(1.0) / 2; atol = 1.0e-3)
    @test isapprox(t[2], log(0.1) / 2; atol = 1.0e-3)
    @test abs(t[3]) < 0.05

    d3 = [0.5, 2.0, 0.1]
    Σ3 = Matrix(Diagonal(d3)) + [0.0 0.01 0.005; 0.01 0.0 0.008; 0.005 0.008 0.0]
    t3 = liepsd_forward(Σ3)
    @test isapprox(t3[1:3], log.(d3) ./ 2; atol = 1.0e-2)
    @test norm(t3[4:6]) < 0.1

    # continuity with the diagonal fast path
    D = Matrix(Diagonal([0.5, 2.0, 0.1, 1.3]))
    P = randn(rng, 4, 4)
    @test isapprox(liepsd_forward(D + 1.0e-9 * (P + P')), liepsd_forward(D); atol = 1.0e-6)

    # block layout: non-diagonal first block, cross-block entries stay exactly zero
    Σb = [2.0 0.5 0.0; 0.5 1.0 0.0; 0.0 0.0 3.0]
    tb = NoLimits._liepsd_forward_blocks(Σb, [1, 1, 2])
    @test tb[1] > tb[2]                       # eigenvalue near 2 stays at dimension 1
    Σbr = liepsd_inverse(tb)
    @test Σbr[1, 3] == 0.0 && Σbr[2, 3] == 0.0
    @test isapprox(Σbr, Σb; rtol = 1.0e-10)

    # per-dimension bounds refer to the start's dimension order
    fe = @fixedEffects begin
        Ω = RealLiePSDMatrix([1.0 0.01; 0.01 0.1]; eigenvalue_lower = [0.5, 0.01])
    end
    θ0t = get_θ0_transformed(fe)
    lo, up = get_bounds_transformed(fe)
    @test all(collect(θ0t[:Ω]) .>= collect(lo[:Ω]))
    @test all(collect(θ0t[:Ω]) .<= collect(up[:Ω]))
    @test_throws ErrorException @fixedEffects begin
        Ω = RealLiePSDMatrix([1.0 0.01; 0.01 0.1]; eigenvalue_lower = [0.01, 0.5])
    end

    # eigenvalue slots are μ = log(eigenvalue) / 2: exp.(2μ) are the eigenvalues
    for n in 2:5
        Σ = _rand_spd(n, rng)
        t = liepsd_forward(Σ)
        @test sort(exp.(2 .* t[1:n])) ≈ eigvals(Symmetric(Σ)) rtol = 1.0e-10
        @test liepsd_inverse(t) ≈ Σ rtol = 1.0e-10
        J = ForwardDiff.jacobian(x -> vec(liepsd_inverse(x)), t)
        h = 1.0e-5
        Jfd = reduce(
            hcat, [
                (
                        vec(liepsd_inverse(t .+ h .* ((1:length(t)) .== k))) .-
                        vec(liepsd_inverse(t .- h .* ((1:length(t)) .== k)))
                    ) ./ (2h)
                    for k in eachindex(t)
            ]
        )
        @test J ≈ Jfd rtol = 1.0e-6
        H = ForwardDiff.hessian(x -> sum(abs2, liepsd_inverse(x)), t)
        @test all(isfinite, H)
        @test H ≈ H' rtol = 1.0e-10
    end

    # transformed bounds: log(bound) / 2
    feb = @fixedEffects begin
        Ω = RealLiePSDMatrix(Matrix(0.5I, 2, 2); eigenvalue_lower = 0.04, eigenvalue_upper = 25.0)
    end
    lob, upb = get_bounds_transformed(feb)
    @test collect(lob[:Ω])[1:2] ≈ fill(log(0.2), 2)
    @test collect(upb[:Ω])[1:2] ≈ fill(log(5.0), 2)

    # the direct constructor takes natural log-eigenvalues
    pd = RealLiePSDMatrix(; log_eigenvalues = log.([4.0, 0.25]), angles = [0.0])
    @test pd.value ≈ Matrix(Diagonal([4.0, 0.25])) atol = 1.0e-14

    # a pinned eigenvalue keeps its natural value under any free parameters
    fep = @fixedEffects begin
        Ω = RealLiePSDMatrix([2.0 0.3; 0.3 1.0]; fix_eigenvalues = [1])
    end
    λpin = maximum(eigvals(Symmetric([2.0 0.3; 0.3 1.0])))   # eigenvector nearest axis 1
    θp = get_θ0_transformed(fep)
    itp = get_inverse_transform(fep)
    for _ in 1:5
        tp = copy(θp)
        tp.Ω .= θp.Ω .+ 0.7 .* randn(rng, length(θp.Ω))
        @test minimum(abs.(eigvals(Symmetric(Matrix(itp(tp).Ω))) .- λpin)) < 1.0e-10
    end

    # structured layout: the natural UQ coordinate of a free eigenvalue slot is the eigenvalue
    fes = @fixedEffects begin
        Ω = RealLiePSDMatrix(
            [2.0 0.5 0.0; 0.5 1.0 0.0; 0.0 0.0 3.0]; blocks = [1, 1, 2], calculate_se = true
        )
    end
    θst = get_θ0_transformed(fes)
    θsu = get_θ0_untransformed(fes)
    lays = get_transforms(fes).forward.specs[1].lie
    nat = NoLimits._natural_coords_from_free(fes, θsu, collect(θst.Ω), [:Ω])
    ev = eigvals(Symmetric([2.0 0.5; 0.5 1.0]))
    @test nat[1:3] ≈ [ev[2], ev[1], 3.0] rtol = 1.0e-10
    @test nat[4] == θst.Ω[4]
    kinds = NoLimits._natural_kinds_for_free(fes, [:Ω])
    @test kinds == [:lie_eigen, :lie_eigen, :lie_eigen, :identity]
    @test NoLimits._scalar_inverse(:lie_eigen, θst.Ω[3]) ≈ 3.0
    @test NoLimits._coords_for_param(Matrix(θsu.Ω), get_transforms(fes).forward.specs[1]; natural = true)[1:3] ≈
        [ev[2], ev[1], 3.0] rtol = 1.0e-10
    @test lays.free_idx == [1, 2, 3, 4]
end

# ---------------------------------------------------------------------------
# 3. ForwardDiff through the inverse map (incl. repeated eigenvalues at Λ = I)
# ---------------------------------------------------------------------------
@testset "RealLiePSDMatrix ForwardDiff correctness" begin
    rng = MersenneTwister(1)
    n = 3
    L = n * (n + 1) ÷ 2

    @testset "gradient finite & matches finite differences" begin
        for _ in 1:3
            t0 = vcat(0.5 .* randn(rng, n), 0.4 .* randn(rng, n * (n - 1) ÷ 2))
            W = Symmetric(randn(rng, n, n)) |> Matrix
            f = t -> sum(liepsd_inverse(t) .* W)
            g = ForwardDiff.gradient(f, t0)
            @test all(isfinite, g)
            gfd = similar(g)
            ε = 1.0e-6
            for k in 1:L
                tp = copy(t0)
                tp[k] += ε
                tm = copy(t0)
                tm[k] -= ε
                gfd[k] = (f(tp) - f(tm)) / (2ε)
            end
            @test isapprox(g, gfd; atol = 1.0e-6)
        end
    end

    @testset "finite & symmetric at Λ = I (repeated eigenvalues)" begin
        t0 = vcat(zeros(n), 0.3 .* randn(rng, n * (n - 1) ÷ 2))
        J = ForwardDiff.jacobian(liepsd_inverse, t0)
        @test all(isfinite, J)
        # Dual output must be exactly symmetric in value and partials.
        td = [
            ForwardDiff.Dual{:t}(t0[i], ntuple(k -> k == i ? 1.0 : 0.0, L)...)
                for i in 1:L
        ]
        Σd = liepsd_inverse(td)
        for i in 1:n, j in 1:n
            @test ForwardDiff.value(Σd[i, j]) == ForwardDiff.value(Σd[j, i])
            @test ForwardDiff.partials(Σd[i, j]) == ForwardDiff.partials(Σd[j, i])
        end
    end
end

# ---------------------------------------------------------------------------
# 4. Jacobianᵀ (`_inv_jac_spec_val`) matches the transform Jacobian
# ---------------------------------------------------------------------------
@testset "RealLiePSDMatrix Jacobianᵀ" begin
    using NoLimits: _inv_jac_spec_val, TransformSpec
    rng = MersenneTwister(7)
    # The size of G must not matter: the exponential behind it is scaled.
    for n in 1:5, scale in (1.0, 1.0e12, 1.0e-12)
        spec = TransformSpec(:Ω, :lie, (n, n), nothing)
        t = vcat(0.5 .* randn(rng, n), 0.4 .* randn(rng, n * (n - 1) ÷ 2))
        G = scale .* randn(rng, n, n)              # raw natural gradient (any G)
        gt = _inv_jac_spec_val(spec, t, G)
        J = ForwardDiff.jacobian(liepsd_inverse, collect(t))
        @test isapprox(gt, J' * vec(G); rtol = 1.0e-12)
    end
    spec = TransformSpec(:Ω, :lie, (3, 3), nothing)
    t = randn(rng, 6)
    @test _inv_jac_spec_val(spec, t, zeros(3, 3)) == zeros(6)
    # A failed likelihood gives a NaN gradient, not an error from `exp`.
    @test all(isnan, _inv_jac_spec_val(spec, t, fill(NaN, 3, 3)))
end

# ---------------------------------------------------------------------------
# 5. @fixedEffects integration: spec, bounds, flat names
# ---------------------------------------------------------------------------
@testset "RealLiePSDMatrix @fixedEffects integration" begin
    fe = @fixedEffects begin
        Ω = RealLiePSDMatrix(
            [1.0 0.0; 0.0 1.0]; eigenvalue_lower = 1.0e-3,
            eigenvalue_upper = 1.0e3, calculate_se = true
        )
    end

    specs = get_transforms(fe).forward.specs
    @test specs[1].kind == :lie
    @test specs[1].size == (2, 2)

    # Identity matrix → log-eigenvalues 0, angle 0.
    θ0t = get_θ0_transformed(fe)
    @test isapprox(collect(θ0t[:Ω]), [0.0, 0.0, 0.0]; atol = 1.0e-14)

    # Untransformed round-trip is the identity matrix.
    θ0u = get_θ0_untransformed(fe)
    @test isapprox(Matrix(θ0u[:Ω]), [1.0 0.0; 0.0 1.0]; atol = 1.0e-14)

    # Transformed bounds: eigenvalue box on the λ block, unbounded α.
    lo, up = get_bounds_transformed(fe)
    @test isapprox(collect(lo[:Ω]), [log(1.0e-3) / 2, log(1.0e-3) / 2, -Inf]; atol = 1.0e-12)
    @test isapprox(collect(up[:Ω]), [log(1.0e3) / 2, log(1.0e3) / 2, Inf]; atol = 1.0e-12)

    # SE mask covers all n(n+1)/2 transformed entries.
    @test count(get_se_mask(fe)) == 3
end

# ---------------------------------------------------------------------------
# 6. UQ natural-scale coordinates (upper triangle, same count as transformed)
# ---------------------------------------------------------------------------
@testset "RealLiePSDMatrix UQ coords (natural scale)" begin
    using NoLimits: _coords_for_param

    fe = @fixedEffects begin
        Ω = RealLiePSDMatrix([2.0 0.5; 0.5 1.0]; calculate_se = true)
    end
    θ0u = get_θ0_untransformed(fe)
    spec = get_transforms(fe).forward.specs[1]

    coords_nat = _coords_for_param(Matrix(θ0u[:Ω]), spec; natural = true)
    @test length(coords_nat) == 3               # upper triangle of a 2×2
    @test isapprox(coords_nat, [2.0, 0.5, 1.0]; atol = 1.0e-12)

    # Count matches transformed coords (Wald delta-method stays square).
    θ0t = get_θ0_transformed(fe)
    coords_trans = _coords_for_param(collect(θ0t[:Ω]), spec; natural = false)
    @test length(coords_trans) == length(coords_nat)
end

# ---------------------------------------------------------------------------
# 6b. Structured covariances: block-diagonal + fixed eigenvalues
# ---------------------------------------------------------------------------
@testset "RealLiePSDMatrix block-diagonal structure" begin
    using NoLimits: _inv_jac_spec_val

    Σ0 = [2.0 0.5 0.0; 0.5 1.0 0.0; 0.0 0.0 3.0]

    @testset "construction validates block-diagonal input" begin
        @test_throws ErrorException RealLiePSDMatrix(
            [
                2.0 0.5 0.1; 0.5 1.0 0.0;
                0.1 0.0 3.0
            ]; blocks = [1, 1, 2]
        )           # nonzero cross-block entry
        @test_throws ErrorException RealLiePSDMatrix(Σ0; blocks = [1, 1])   # wrong length
        p = RealLiePSDMatrix(Σ0; blocks = [1, 1, 2])
        @test p.blocks == [1, 1, 2]
    end

    fe = @fixedEffects begin
        Ω = RealLiePSDMatrix(
            [2.0 0.5 0.0; 0.5 1.0 0.0; 0.0 0.0 3.0];
            blocks = [1, 1, 2], eigenvalue_lower = 1.0e-3, eigenvalue_upper = 1.0e3,
            calculate_se = true
        )
    end
    θ0t = get_θ0_transformed(fe)
    θ0u = get_θ0_untransformed(fe)
    spec = get_transforms(fe).forward.specs[1]

    @testset "drops cross-block coefficients from the optimizer" begin
        # 3×3 full = 6 params; block-diag [1,1,2] drops the 2 cross-block angles → 4 free.
        @test length(θ0t.Ω) == 4
        @test spec.lie !== nothing
        @test spec.lie.fixed_idx == [5, 6]           # cross-block angle positions
        @test spec.lie.fixed_val == [0.0, 0.0]
        @test isapprox(Matrix(θ0u.Ω), Σ0; atol = 1.0e-10)
    end

    @testset "block-diagonal structure preserved under any free params" begin
        it = get_inverse_transform(fe)
        rng = MersenneTwister(3)
        for _ in 1:5
            tp = copy(θ0t)
            tp.Ω .= θ0t.Ω .+ 0.8 .* randn(rng, 4)
            Σp = Matrix(it(tp).Ω)
            @test abs(Σp[1, 3]) < 1.0e-12
            @test abs(Σp[2, 3]) < 1.0e-12
            @test minimum(eigen(Symmetric(Σp)).values) > 0
        end
    end

    @testset "Jacobianᵀ matches structured inverse Jacobian" begin
        rng = MersenneTwister(9)
        for _ in 1:3
            t = θ0t.Ω .+ 0.5 .* randn(rng, 4)
            G = randn(rng, 3, 3)
            gt = _inv_jac_spec_val(spec, collect(t), G)
            J = ForwardDiff.jacobian(
                x -> NoLimits._liepsd_inverse_layout(x, spec.lie), collect(t)
            )
            @test isapprox(gt, J' * vec(G); atol = 1.0e-9)
        end
    end

    @testset "restricted InverseWishart prior is the per-block conditional (#532)" begin
        # On block-diagonal Σ, IW(ν, Ψ) restricted to the blocks is ∏_b IW(ν + n - n_b, Ψ_b)
        # up to a constant; the volume term is the Jacobian of z ↦ within-block entries.
        ν, Ψ = 6.0, [2.0 0.3 0.0; 0.3 1.5 0.0; 0.0 0.0 1.0]
        p = NoLimits._StructuredLiePrior(
            NoLimits._SafeMatrixPrior(InverseWishart(ν, Ψ), :Ω), spec.lie,
            NoLimits._structured_lie_base(spec.lie, collect(θ0t.Ω)), :Ω
        )
        within(t) = (S = NoLimits._liepsd_inverse_layout(t, spec.lie); [S[1, 1], S[2, 1], S[2, 2], S[3, 3]])
        function cond_logpdf(t)
            S = NoLimits._liepsd_inverse_layout(t, spec.lie)
            return logpdf(InverseWishart(ν + 1, Ψ[1:2, 1:2]), S[1:2, 1:2]) +
                logpdf(InverseWishart(ν + 2, Ψ[3:3, 3:3]), S[3:3, 3:3]) +
                logabsdet(ForwardDiff.jacobian(within, t))[1]
        end
        rng = MersenneTwister(12)
        diffs = map(1:4) do _
            t = collect(θ0t.Ω) .+ 0.6 .* randn(rng, 4)
            NoLimits._structured_lie_logprior(p, t) - cond_logpdf(t)
        end
        @test maximum(diffs) - minimum(diffs) < 1.0e-9
        t = collect(θ0t.Ω)
        @test NoLimits._mcmc_prior_correction(p, t) + logpdf(p.base, t) ≈
            NoLimits._structured_lie_logprior(p, t)
        g = ForwardDiff.gradient(x -> NoLimits._structured_lie_logprior(p, x), t)
        @test all(isfinite, g)
        @test NoLimits._mcmc_sampling_value(p, NoLimits._mcmc_natural_value(p, t)) ≈ t
        # a `RealDiagonalMatrix` with a matrix prior is stored as a vector
        @test NoLimits._mcmc_sampling_value(InverseWishart(ν, Ψ), [1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]

        # Σ(z) and the restricted density are periodic in the rotation coefficient (period
        # π), so the target is restricted to one period around the start (#561): the base
        # bounds the 2x2 rotation, the correction is -Inf outside, and a start whose
        # coefficient lies outside is moved into the period without changing Σ.
        e4 = [0.0, 0.0, 0.0, 1.0]
        @test NoLimits._liepsd_inverse_layout(t .+ π .* e4, spec.lie) ≈ NoLimits._liepsd_inverse_layout(t, spec.lie)
        @test NoLimits._structured_lie_logprior(p, t .+ π .* e4) ≈ NoLimits._structured_lie_logprior(p, t)
        @test NoLimits._liepsd_rotation_block_sizes(spec.lie) == [0, 0, 0, 2]
        @test minimum(p.base.v[4]) ≈ t[4] - π / 2 && maximum(p.base.v[4]) ≈ t[4] + π / 2
        @test p.base.v[1] == Normal(t[1], 1.0)
        @test NoLimits._mcmc_prior_correction(p, t .+ 2.0 .* e4) == -Inf
        for shift in (1.9, -2.6, 7.0)
            Σs = NoLimits._liepsd_inverse_layout(t .+ shift .* e4, spec.lie)
            zs = NoLimits._mcmc_sampling_value(p, Σs)
            @test insupport(p.base, zs)
            @test NoLimits._liepsd_inverse_layout(zs, spec.lie) ≈ Σs
        end

        # A block of 3 dimensions: generator spectral norm at most π (-Inf outside).
        fe3 = @fixedEffects begin
            Ω3 = RealLiePSDMatrix(
                [2.0 0.5 0.1 0.0; 0.5 1.0 0.2 0.0; 0.1 0.2 1.5 0.0; 0.0 0.0 0.0 3.0]; blocks = [1, 1, 1, 2]
            )
        end
        lay3 = NoLimits._spec_map(fe3)[:Ω3].lie
        z3 = collect(get_θ0_transformed(fe3).Ω3)
        @test NoLimits._liepsd_rotation_block_sizes(lay3) == [0, 0, 0, 0, 3, 3, 3]
        @test NoLimits._liepsd_in_domain(z3, lay3)
        @test !NoLimits._liepsd_in_domain([z3[1:4]; 2.0; 2.0; 2.0], lay3)
        p3 = NoLimits._StructuredLiePrior(
            NoLimits._SafeMatrixPrior(InverseWishart(8.0, Matrix(4.0I, 4, 4)), :Ω3), lay3,
            NoLimits._structured_lie_base(lay3, z3), :Ω3
        )
        @test NoLimits._structured_lie_logprior(p3, [z3[1:4]; 2.0; 2.0; 2.0]) == -Inf
        @test all(isfinite, ForwardDiff.gradient(x -> NoLimits._structured_lie_logprior(p3, x), z3))
    end

    @testset "UQ natural-coord count equals transformed count" begin
        using NoLimits: _coords_for_param
        coords_t = _coords_for_param(collect(θ0t.Ω), spec; natural = false)
        coords_n = _coords_for_param(Matrix(θ0u.Ω), spec; natural = true)
        @test length(coords_t) == 4
        @test length(coords_n) == 4
    end
end

@testset "RealLiePSDMatrix fixed eigenvalues" begin
    fe = @fixedEffects begin
        Ω = RealLiePSDMatrix(
            [2.0 0.0; 0.0 3.0]; fix_eigenvalues = [1],
            calculate_se = true
        )
    end
    θ0t = get_θ0_transformed(fe)
    spec = get_transforms(fe).forward.specs[1]
    @test length(θ0t.Ω) == 2                         # 3 full − 1 fixed eigenvalue
    @test spec.lie.fixed_idx == [1]
    @test isapprox(spec.lie.fixed_val, [log(2.0) / 2]; atol = 1.0e-12)

    it = get_inverse_transform(fe)
    tp = copy(θ0t)
    tp.Ω .= θ0t.Ω .+ [0.4, 0.3]
    Σp = Matrix(it(tp).Ω)
    # The fixed eigenvalue stays pinned at 2.0 regardless of the free params.
    @test minimum(abs.(sort(eigen(Symmetric(Σp)).values) .- 2.0)) < 1.0e-10

    # forward∘inverse round-trips when the pinned eigenvalue is not the smallest.
    fe1 = @fixedEffects begin
        Ω = RealLiePSDMatrix([1.0 0.0; 0.0 1.0]; fix_eigenvalues = [1])
    end
    fw1 = get_transform(fe1)
    iv1 = get_inverse_transform(fe1)
    t1 = [-1.392, -0.423]
    nat1 = iv1(ComponentArray(Ω = t1))
    @test isapprox(collect(fw1(nat1).Ω), t1; atol = 1.0e-8)
    fe3 = @fixedEffects begin
        Ω = RealLiePSDMatrix(Matrix(1.0I, 3, 3); fix_eigenvalues = [2])
    end
    fw3 = get_transform(fe3)
    iv3 = get_inverse_transform(fe3)
    rng = MersenneTwister(3)
    for _ in 1:10
        nat3 = iv3(ComponentArray(Ω = 0.8 .* randn(rng, 5)))
        @test isapprox(iv3(fw3(nat3)).Ω, nat3.Ω; atol = 1.0e-9)
    end
    # identity start: the pinned value is already in place, so no rotation
    @test all(iszero, get_θ0_transformed(fe3).Ω)

    # A diagonal natural matrix holding the pinned eigenvalue at another position
    # (start values, constants) must map back to itself.
    fe4 = @fixedEffects begin
        Ω = RealLiePSDMatrix([3.0 0.4 0.2; 0.4 2.0 0.1; 0.2 0.1 1.0]; fix_eigenvalues = [3])
    end
    p4 = exp(2 * get_transforms(fe4).forward.specs[1].lie.fixed_val[1])
    for v in ([p4, 1.5, 0.8], [1.5, p4, 0.8], [0.8, 1.5, p4], [p4, 0.8, p4])
        nat4 = ComponentArray(Ω = Matrix(Diagonal(v)))
        @test isapprox(Matrix(get_inverse_transform(fe4)(get_transform(fe4)(nat4)).Ω), nat4.Ω; atol = 1.0e-10)
    end
    fe5 = @fixedEffects begin
        Ω = RealLiePSDMatrix(
            [1.0 0.3 0 0; 0.3 2.0 0 0; 0 0 4.0 0.5; 0 0 0.5 0.6];
            blocks = [1, 1, 2, 2], fix_eigenvalues = [3]
        )
    end
    p5 = exp(2 * get_transforms(fe5).forward.specs[1].lie.fixed_val[1])
    nat5 = ComponentArray(Ω = Matrix(Diagonal([1.2, 0.7, 2.5, p5])))
    @test isapprox(Matrix(get_inverse_transform(fe5)(get_transform(fe5)(nat5)).Ω), nat5.Ω; atol = 1.0e-10)

    # Equal fixed eigenvalues in one block (#630): rotations between their dimensions leave
    # Σ unchanged, so these coefficients are dropped and the Jacobian has full rank.
    fe6 = @fixedEffects begin
        Ω = RealLiePSDMatrix(
            Matrix(Diagonal([1.0, 1.0, 2.0])); fix_eigenvalues = [1, 2],
            prior = InverseWishart(6.0, Matrix(4.0I, 3, 3))
        )
    end
    lay6 = get_transforms(fe6).forward.specs[1].lie
    @test lay6.free_idx == [3, 5, 6]                 # λ₃, α₁₃, α₂₃; α₁₂ dropped
    @test get_θ0_transformed(fe6).Ω == [log(2.0) / 2, 0.0, 0.0]
    @test length(NoLimits.get_bounds_transformed(fe6)[1].Ω) == 3
    @test NoLimits._liepsd_rotation_block_sizes(lay6) == [0, 3, 3]
    p6 = NoLimits._turing_priors(fe6, [:Ω]).Ω
    vech_jac(z, lay) = ForwardDiff.jacobian(t -> NoLimits._vech_lower(NoLimits._liepsd_inverse_layout(t, lay)), z)
    rng6 = MersenneTwister(630)
    for _ in 1:20
        z = [log(2.0) / 2 + 0.5 * randn(rng6); 0.7 .* randn(rng6, 2)]
        z[2:3] .*= min(1.0, 1.5 / norm(z[2:3]))      # rotation angle below π/2
        @test rank(vech_jac(z, lay6)) == 3
        Σ = NoLimits._liepsd_inverse_layout(z, lay6)
        @test count(v -> abs(v - 1.0) < 1.0e-10, eigvals(Symmetric(Σ))) == 2
        @test NoLimits._liepsd_forward_layout(Σ, lay6) ≈ z atol = 1.0e-8
        # sphere chart: Σ = I + (exp(2μ₃) - 1) u uᵀ, u = (sin(r) v / r, cos(r)), v = z[2:3],
        # r = |v|; the second preimage in the domain r ≤ π is -(π - r) v / r
        r = norm(z[2:3])
        u = [sin(r) / r .* z[2:3]; cos(r)]
        @test Σ ≈ I + (exp(2 * z[1]) - 1) .* (u * u') atol = 1.0e-12
        z2 = [z[1]; -(π - r) / r .* z[2:3]]
        @test NoLimits._liepsd_inverse_layout(z2, lay6) ≈ Σ atol = 1.0e-10
        @test NoLimits._liepsd_in_domain(z2, lay6)
        @test !NoLimits._liepsd_in_domain([z[1]; (π + 1.0e-6) / r .* z[2:3]], lay6)
        # the log prior is finite and continuous (before: -Inf or decided by rounding)
        lp = NoLimits._structured_lie_logprior(p6, z)
        @test isfinite(lp)
        @test NoLimits._structured_lie_logprior(p6, z .+ 1.0e-7) ≈ lp atol = 1.0e-4
    end
    z6 = collect(get_θ0_transformed(fe6).Ω)
    @test all(isfinite, ForwardDiff.gradient(x -> NoLimits._structured_lie_logprior(p6, x), z6))
    # a matrix outside the structured set is mapped into it, and stays there
    z6p = NoLimits._liepsd_forward_layout([1.3 0.2 0.1; 0.2 0.9 0.3; 0.1 0.3 2.2], lay6)
    Σ6p = NoLimits._liepsd_inverse_layout(z6p, lay6)
    @test count(v -> abs(v - 1.0) < 1.0e-10, eigvals(Symmetric(Σ6p))) == 2
    @test NoLimits._liepsd_forward_layout(Σ6p, lay6) ≈ z6p atol = 1.0e-8

    # a repeated eigenvalue of a non-diagonal start differs by rounding: same layout
    Q7 = exp([0.0 0.3 -0.2; -0.3 0.0 0.5; 0.2 -0.5 0.0])
    S7 = Matrix(Symmetric(Q7 * Diagonal([1.0, 1.0, 2.0]) * Q7'))
    lay7 = NoLimits._build_lie_layout(S7, [1, 1, 1], [1, 2])
    @test lay7.free_idx == [3, 5, 6] && lay7.fixed_val[1] == lay7.fixed_val[2]
    @test NoLimits._liepsd_inverse_layout(NoLimits._liepsd_forward_layout(S7, lay7), lay7) ≈ S7 atol = 1.0e-10
    # distinct fixed eigenvalues, or equal ones in different blocks: layout as before
    lay8 = NoLimits._build_lie_layout(Matrix(Diagonal([1.0, 1.0 + 1.0e-6, 2.0])), [1, 1, 1], [1, 2])
    @test lay8.free_idx == [3, 4, 5, 6] && lay8.fixed_val == [0.0, log(1.0 + 1.0e-6) / 2]
    @test NoLimits._build_lie_layout(Matrix(Diagonal([1.0, 1.0, 2.0])), [1, 2, 2], [1, 2]).free_idx == [3, 6]
    # all eigenvalues of a block fixed and equal: no free coordinate
    lay9 = NoLimits._build_lie_layout(Matrix(1.0I, 2, 2), [1, 1], [1, 2])
    @test isempty(lay9.free_idx)
    @test NoLimits._liepsd_inverse_layout(NoLimits._liepsd_forward_layout([1.2 0.3; 0.3 0.8], lay9), lay9) ≈ I

    # Two or more other dimensions in the block: full rank and round trip as well, but the
    # rotation domain of the restricted prior is not established, so MCMC/VI reject it.
    fe10 = @fixedEffects begin
        Ω = RealLiePSDMatrix(
            Matrix(Diagonal([1.0, 1.0, 2.0, 3.0])); fix_eigenvalues = [1, 2],
            prior = InverseWishart(7.0, Matrix(4.0I, 4, 4))
        )
    end
    lay10 = get_transforms(fe10).forward.specs[1].lie
    @test length(lay10.free_idx) == 7                # 2 λ + 5 α (α₁₂ dropped)
    for _ in 1:10
        z = collect(get_θ0_transformed(fe10).Ω) .+ 0.5 .* randn(rng6, 7)
        @test rank(vech_jac(z, lay10)) == 7
        Σ = NoLimits._liepsd_inverse_layout(z, lay10)
        @test NoLimits._liepsd_inverse_layout(NoLimits._liepsd_forward_layout(Σ, lay10), lay10) ≈ Σ atol = 1.0e-9
    end
    err10 = try
        NoLimits._turing_priors(fe10, [:Ω])
        nothing
    catch e
        e
    end
    @test err10 isa ErrorException && occursin("equal fixed eigenvalues", sprint(showerror, err10))
end

@testset "RealLiePSDMatrix eigenpairs next to pinned dimensions" begin
    # Eigenvalue i belongs to the eigenvector closest to dimension i, with or without a pin:
    # the pinned start is the start without a pin, less the pinned coordinate.
    S = [3.0 0.15 0.2 0.03; 0.15 0.5 0.1 0.02; 0.2 0.1 8.0 0.05; 0.03 0.02 0.05 0.2]
    fe = @fixedEffects begin
        F = RealLiePSDMatrix(S)
        Ω = RealLiePSDMatrix(S; fix_eigenvalues = [2], eigenvalue_upper = [Inf, Inf, Inf, 0.5])
    end
    θt = get_θ0_transformed(fe)
    @test θt.Ω ≈ θt.F[[1; 3:10]] atol = 1.0e-12
    @test exp.(2 .* θt.Ω[1:3]) ≈ [3.0, 8.0, 0.2] rtol = 0.01
    @test_throws r"at dimension 1, outside eigenvalue_upper" @fixedEffects begin
        Ω = RealLiePSDMatrix(S; fix_eigenvalues = [2], eigenvalue_upper = [1.0, Inf, Inf, Inf])
    end

    # Also with equal eigenvalues, where the pinned dimension got the first of them: the start was
    # turned by 90 degrees and fits ended at a worse optimum.
    layout(M, pins) = NoLimits._build_lie_layout(M, ones(Int, size(M, 1)), pins)
    equal_variances = [1.0 0 0 0; 0 1.0 0 0; 0 0 1.0 0.5; 0 0 0.5 1.0]
    equal_correlations = Matrix(0.6I, 5, 5) .+ 0.4
    for M in (S, equal_variances, equal_correlations, [1.0 0.5 0; 0.5 1.0 0; 0 0 1.5]), d in axes(M, 1)
        lay = layout(M, [d])
        @test NoLimits._liepsd_forward_layout(M, lay) ≈ liepsd_forward(M)[lay.free_idx] atol = 1.0e-12
    end

    # The pinned value of a diagonal matrix at another position: the other dimensions keep theirs.
    back(M, lay) = NoLimits._liepsd_inverse_layout(NoLimits._liepsd_forward_layout(M, lay), lay)
    lay4 = layout(Matrix(Diagonal([1.0, 2.0, 3.0, 4.0])), [1])
    z4 = NoLimits._liepsd_forward_layout(Matrix(Diagonal([2.5, 3.5, 1.0, 4.5])), lay4)
    @test exp.(2 .* z4[1:3]) ≈ [3.5, 2.5, 4.5]
    rank1 = [1.0 0.0; 0.0 0.0]
    @test back(rank1, layout(rank1, [2])) ≈ rank1
    # A free eigenvalue equal to the pinned one, whose axis is not the closest: 50 degrees
    # between dimensions 1 and 2, eigenvalue 1 at dimension 3.
    z50 = [log(2.0) / 2, 0.0, log(4.0) / 2, 5π / 18, 0.0, 0.0, 0.0, 0.0, 0.0]
    @test NoLimits._liepsd_forward_layout(NoLimits._liepsd_inverse_layout(z50, lay4), lay4) ≈ z50 atol = 1.0e-10

    # The logarithm lost a rotation with half turns in two planes: a declared start, then a
    # matrix with both pinned values at other dimensions.
    M7 = Matrix(Diagonal([7.0, 3.0, 6.0, 4.0, 5.0, 2.0, 1.0]))
    M7[3, 4] = M7[4, 3] = 0.223
    @test back(M7, layout(M7, [2])) ≈ M7 rtol = 1.0e-10
    M6 = Matrix(Diagonal([3.3, 4.4, 1.0, 2.0, 5.5, 6.6]))
    M6[5, 6] = M6[6, 5] = 0.7
    lay6 = layout(Matrix(Diagonal(collect(1.0:6.0))), [1, 2])
    @test back(M6, lay6) ≈ M6 rtol = 1.0e-10
    U = NoLimits._liepsd_avoid_half_turns(Matrix(Diagonal([1.0, -1.0, 1.0, -1.0, 1.0])))
    @test U == I

    # vectors of a repeated eigenvalue that are not orthogonal, as `eigen` can return them
    vals, V = NoLimits._liepsd_near_identity([1.0, 2.0, 2.0], [1.0 0.0 0.0; 0.0 1.0 0.02; 0.0 0.0 sqrt(1 - 0.02^2)])
    @test V'V ≈ I && V * Diagonal(vals) * V' ≈ Diagonal([1.0, 2.0, 2.0])
end

@testset "RealLiePSDMatrix constants keep blocks and pinned eigenvalues" begin
    fe = @fixedEffects begin
        Ω = RealLiePSDMatrix(Matrix(Diagonal([1.5, 0.5, 0.3])); fix_eigenvalues = [2])
    end
    spec = only(get_transforms(fe).forward.specs)
    check(M) = NoLimits._validate_constant_domain(:Ω, spec, M)
    M = NoLimits._liepsd_inverse_layout([0.3, -0.7, 0.2, -0.1, 0.15], spec.lie)
    @test check(M) === nothing
    @test check(round.(M; digits = 4)) === nothing      # as typed from a report
    @test_throws r"constants.Ω must have the declared blocks and the eigenvalues that .* pins at the declared start \(0\.\d+\)" check(
        [2.0 0.4 0.1; 0.4 0.6 0.05; 0.1 0.05 0.2]
    )

    # A change counts on the scale of its dimensions: a small variance next to a large one, and
    # small covariances between blocks.
    fe2 = @fixedEffects begin
        Ω = RealLiePSDMatrix([4.0e6 0.0; 0.0 0.25]; fix_eigenvalues = [2])
        B = RealLiePSDMatrix([1.0e-9 0.0; 0.0 1.0e-9]; blocks = [1, 2])
        C = RealLiePSDMatrix([1.0 0.0; 0.0 1.0e-14]; fix_eigenvalues = [2])
    end
    specΩ, specB, specC = get_transforms(fe2).forward.specs
    checkΩ(M) = NoLimits._validate_constant_domain(:Ω, specΩ, M)
    for M in ([4.0e6 0.0; 0.0 0.5], [4.0e6 500.0; 500.0 0.5])
        @test_throws r"its entry \(2, 2\) would be 0\.\d+ instead of 0\.5" checkΩ(M)
    end
    V = NoLimits._liepsd_inverse_layout([log(4.0e6) / 2, 1.0e-4], specΩ.lie)
    for M in (V, round.(V; sigdigits = 3), Float32.(V))
        @test checkΩ(M) === nothing
    end
    # a collapsed variance that differs only by the rounding of the largest entry
    @test NoLimits._validate_constant_domain(:C, specC, [1.0 0.0; 0.0 1.1e-14]) === nothing
    @test_throws r"constants.B must have the declared blocks" NoLimits._validate_constant_domain(
        :B, specB, [1.0e-9 5.0e-10; 5.0e-10 1.0e-9]
    )
end

# ---------------------------------------------------------------------------
# 7. Model integration + end-to-end estimation (RE covariance)
# ---------------------------------------------------------------------------
@testset "RealLiePSDMatrix as random-effect covariance" begin
    using DataFrames

    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5, scale = :log)
            Ω = RealLiePSDMatrix(
                [1.0 0.0; 0.0 1.0]; eigenvalue_lower = 1.0e-3,
                eigenvalue_upper = 1.0e3
            )
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + η[1] + η[2] * t, σ)
        end
    end

    rng = MersenneTwister(2020)
    ids = repeat(1:12, inner = 4)
    tt = repeat([0.0, 1.0, 2.0, 3.0], 12)
    y = 1.0 .+ 0.2 .* tt .+ 0.3 .* randn(rng, length(ids))
    df = DataFrame(ID = ids, t = tt, y = y)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    res_lap = fit_model(dm, NoLimits.Laplace())
    @test NoLimits.get_converged(res_lap)
    Ω_est = NoLimits.get_params(res_lap; scale = :untransformed).Ω
    @test issymmetric(Matrix(Ω_est))
    @test minimum(eigen(Symmetric(Matrix(Ω_est))).values) > 0

    # FOCEI exercises the analytic Jacobianᵀ path and should agree with Laplace.
    res_foc = fit_model(dm, NoLimits.FOCEI())
    @test NoLimits.get_converged(res_foc)
    @test isapprox(
        NoLimits.get_objective(res_lap), NoLimits.get_objective(res_foc);
        atol = 1.0e-2
    )
end

@testset "RealLiePSDMatrix block-diagonal RE covariance end-to-end" begin
    using DataFrames

    # Three random effects; a block-diagonal covariance couples RE 1&2 but not RE 3.
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5, scale = :log)
            Ω = RealLiePSDMatrix(
                Matrix{Float64}(I, 3, 3); blocks = [1, 1, 2],
                eigenvalue_lower = 1.0e-3, eigenvalue_upper = 1.0e3, calculate_se = true,
                prior = InverseWishart(6.0, Matrix{Float64}(I, 3, 3))
            )
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(3), Ω); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + η[1] + η[2] * t + η[3] * t^2, σ)
        end
    end

    rng = MersenneTwister(11)
    ids = repeat(1:15, inner = 4)
    tt = repeat([0.0, 1.0, 2.0, 3.0], 15)
    y = 1.0 .+ 0.2 .* tt .+ 0.3 .* randn(rng, length(ids))
    df = DataFrame(ID = ids, t = tt, y = y)
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)

    # the sampler that starts from a BayesVEM fit would mix up the eigenvalues of a block
    @test_throws r"Ω is a covariance matrix with blocks" fit_model(
        dm, NoLimits.MCMC(; sampler = :bayesvem); constants = (; a = 1.0, σ = 0.5)
    )
    # a constant outside the blocks would lose its covariances
    coupled = [1.0 0.1 0.2; 0.1 1.0 0.0; 0.2 0.0 1.0]
    @test_throws r"constants.Ω must be block-diagonal" fit_model(
        dm, NoLimits.Laplace(); constants = (; Ω = coupled)
    )
    # Pooled holds the covariance at its start and stores it as it used it, with the declared
    # blocks: identifiability_report and compute_uq check the stored constants again.
    rp = fit_model(dm, NoLimits.Pooled(); theta_0_untransformed = (; Ω = coupled))
    stored = NoLimits.get_fit_kwargs(rp).constants
    @test stored.Ω ≈ [1.0 0.1 0.0; 0.1 1.0 0.0; 0.0 0.0 1.0]
    @test stored.Ω == NoLimits.get_params(rp; scale = :untransformed).Ω
    @test NoLimits._validate_constants_penalty(NoLimits.get_fixed(model), stored, NamedTuple()) === nothing

    res = fit_model(dm, NoLimits.Laplace())
    @test NoLimits.get_converged(res)
    Ω_est = Matrix(NoLimits.get_params(res; scale = :untransformed).Ω)
    # The estimated covariance must retain the enforced block-diagonal zeros.
    @test abs(Ω_est[1, 3]) < 1.0e-8
    @test abs(Ω_est[2, 3]) < 1.0e-8
    @test minimum(eigen(Symmetric(Ω_est)).values) > 0

    # The chain holds the free coordinates Ω[1..4] (#532). Chain UQ reports eigenvalues
    # exp(2z) for the eigenvalue slots and the rotation coefficient as sampled.
    using MCMCChains
    nms = vcat([:a, :σ], [Symbol("Ω[$k]") for k in 1:4])
    z = 0.2 .* randn(MersenneTwister(4), 20, 4)
    vals = reshape(hcat(1.0 .+ 0.1 .* randn(MersenneTwister(5), 20), fill(0.3, 20), z), 20, 6, 1)
    res_c = NoLimits.build_fit_result(
        dm, NoLimits.MCMC(), MCMCChains.Chains(vals, nms); sampler = nothing, n_samples = 20
    )
    uq = compute_uq(res_c; method = :chain)
    pn = NoLimits.get_uq_parameter_names(uq; scale = :natural)
    dr = NoLimits.get_uq_draws(uq; scale = :natural)
    @test sort(dr[:, findfirst(==(:Ω_1), pn)]) == sort(exp.(2 .* z[:, 1]))
    @test sort(dr[:, findfirst(==(:Ω_4), pn)]) == sort(z[:, 4])
    # get_params is the mean of the matrices Σ(z_i), not Σ at the mean of z (#561).
    θc = NoLimits.get_params(res_c; scale = :untransformed)
    spec_Ω = NoLimits._spec_map(NoLimits.get_fixed(NoLimits.get_model(dm)))[:Ω]
    @test θc.Ω[1, 3] == 0 && θc.Ω[2, 3] == 0
    w0 = NoLimits._mcmc_warmup(res_c)
    Σbar = sum(NoLimits._liepsd_inverse_layout(z[i, :], spec_Ω.lie) for i in (w0 + 1):20) ./ (20 - w0)
    @test isapprox(Matrix(θc.Ω), Σbar; atol = 1.0e-12)
end

@testset "RealLiePSDMatrix bounds in the SAEM and MCEM M-steps" begin
    using DataFrames

    function clip(S, lo, up)
        F = eigen(Symmetric(S))
        return F.vectors * Diagonal(clamp.(F.values, lo, up)) * F.vectors'
    end
    S = [2.0 0.9 0.3; 0.9 0.5 0.1; 0.3 0.1 0.1]
    # one interval for the whole matrix, then one per block: eigenvalues are clipped per block
    fe = @fixedEffects begin
        Ω = RealLiePSDMatrix(Matrix(0.5I, 3, 3); eigenvalue_lower = 0.2, eigenvalue_upper = 1.0)
        B = RealLiePSDMatrix(
            Matrix(0.5I, 3, 3); blocks = [1, 1, 2],
            eigenvalue_lower = [0.1, 0.1, 0.3], eigenvalue_upper = [1.0, 1.0, Inf]
        )
        D = RealLiePSDMatrix(Matrix(0.5I, 3, 3); eigenvalue_upper = [1.0, 2.0, 1.0])
        P = RealLiePSDMatrix(Matrix(0.5I, 3, 3); fix_eigenvalues = [1])
        F = RealLiePSDMatrix(Matrix(0.5I, 3, 3))
    end
    @test NoLimits._em_project_lie(fe, :Ω, S) ≈ clip(S, 0.2, 1.0) rtol = 1.0e-10
    B = NoLimits._em_project_lie(fe, :B, S)
    @test B[1:2, 1:2] ≈ clip(S[1:2, 1:2], 0.1, 1.0) rtol = 1.0e-10
    @test B[3, 3] ≈ 0.3 && iszero(B[1:2, 3])
    @test NoLimits._em_project_lie(fe, :F, S) === S
    # no closed form with different bounds inside a block or a pinned eigenvalue
    @test [NoLimits._em_lie_closed_form(fe, t) for t in (:Ω, :B, :D, :P, :F)] ==
        [true, true, false, false, true]

    # the variance floor of the annealing phase does not lift an eigenvalue above its bound
    θ = ComponentArray(; Ω = [0.505 0.495; 0.495 0.505])
    fe2 = @fixedEffects begin
        Ω = RealLiePSDMatrix(Matrix(0.95I, 2, 2); eigenvalue_upper = 1.0)
    end
    floored = NoLimits._saem_apply_sa_anneal_clamp(
        θ, (; Ω = 0.95), (; Ω = Matrix(0.95I, 2, 2)), 1, 10, 0.95, :exponential, fe2
    )
    @test maximum(eigvals(Symmetric(Matrix(floored.Ω)))) <= 1.0 + 1.0e-10

    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            b = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
            Ω = RealLiePSDMatrix([0.3 0.0; 0.0 0.3]; eigenvalue_upper = 0.6)
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + η[1] + (b + η[2]) * t, σ)
        end
    end
    # variances 1 and correlation 0.8: the unconstrained estimate has an eigenvalue near 1.4
    rng = Xoshiro(1)
    C = cholesky([1.0 0.8; 0.8 1.0]).L
    df = DataFrame(ID = Int[], t = Float64[], y = Float64[])
    for i in 1:60
        e = C * randn(rng, 2)
        for t in 0:0.5:3
            push!(df, (i, t, 1 + e[1] + (0.5 + e[2]) * t + 0.3 * randn(rng)))
        end
    end
    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test haskey(NoLimits._saem_resolve_closed_form_config(dm, NoLimits.SAEM().saem).re_cov_params, :η)
    est(m) = Matrix(NoLimits.get_params(fit_model(dm, m; rng = Xoshiro(1)); scale = :untransformed).Ω)
    ref = est(NoLimits.FOCEI())   # the exact constrained estimate: the model is linear in η
    @test maximum(eigvals(Symmetric(ref))) ≈ 0.6 rtol = 1.0e-6
    for m in (
            NoLimits.SAEM(maxiters = 100), NoLimits.SAEM(maxiters = 100, builtin_stats = :none),
            NoLimits.MCEM(maxiters = 15),
        )
        Ω = est(m)
        @test maximum(eigvals(Symmetric(Ω))) <= 0.6 * (1 + 1.0e-8)
        @test Ω ≈ ref atol = 0.08
    end
end

@testset "cholesky_sinh and partial_correlation: maps, gradients, constraints" begin
    rng = Xoshiro(7)
    Σ = _rand_spd(4, rng)
    fe = @fixedEffects begin
        S = RealPSDMatrix(Σ; scale = :cholesky_sinh, calculate_se = true)
        P = RealSDCorrelationMatrix(Σ; fix_sds = [3, 1], sd_lower = [0.0, 0.1, 0.0, 0.2], sd_upper = 100.0, calculate_se = true)
    end
    ft, it = NoLimits.get_transform(fe), NoLimits.get_inverse_transform(fe)
    θ = NoLimits.get_θ0_untransformed(fe)
    θt = ft(θ)
    @test length(θt.S) == 10 && length(θt.P) == 8
    @test it(θt).S ≈ Σ rtol = 1.0e-12
    @test it(θt).P ≈ Σ rtol = 1.0e-12
    names = NoLimits.get_flat_names(fe)
    @test length(names) == length(θt) && !(:P_1_1 in names) && !(:P_3_3 in names) && :P_2_2 in names && :P_4_3 in names

    # any free vector gives a covariance matrix with the fixed SDs, and is recovered from it
    x = ComponentArray(randn(rng, length(θt)), getaxes(θt))
    θx = it(x)
    @test issymmetric(Matrix(θx.P)) && isposdef(Matrix(θx.P)) && isposdef(Matrix(θx.S))
    @test diag(θx.P)[[1, 3]] ≈ diag(Σ)[[1, 3]] rtol = 1.0e-14
    @test ft(θx).P ≈ x.P rtol = 1.0e-10
    @test it(ft(θx)).S ≈ θx.S rtol = 1.0e-12

    # a not symmetric gradient, against ForwardDiff through the inverse map
    G = ComponentArray(randn(rng, length(θ)), getaxes(θ))
    F = z -> dot(G, it(ComponentArray(z, getaxes(θt))))
    @test collect(apply_inv_jacobian_T(it, x, G)) ≈ ForwardDiff.gradient(F, collect(x)) rtol = 1.0e-10
    H = ForwardDiff.hessian(F, collect(x))
    @test isapprox(H, H'; rtol = 1.0e-8) && all(isfinite, H)
    # change of variables: the free entries of the lower triangle, without the fixed variances
    free = vcat(1:10, 10 .+ setdiff(1:10, [1, 8]))
    vech = z -> (θz = it(ComponentArray(z, getaxes(θt))); vcat(NoLimits._vech_lower(θz.S), NoLimits._vech_lower(θz.P))[free])
    @test NoLimits.logabsdetjac(it, x) ≈ logabsdet(ForwardDiff.jacobian(vech, collect(x)))[1] rtol = 1.0e-10
    @test NoLimits._coords_on_transformed_layout(fe, θx, [:S, :P]; natural = true) ≈ vech(collect(x)) rtol = 1.0e-12
    @test length(NoLimits._chain_keys_for_free(fe, [:S, :P])) == length(x)

    lo, up = NoLimits.get_bounds_transformed(fe)
    @test lo.P ≈ [-Inf, -Inf, -Inf, log(0.1), -Inf, -Inf, -Inf, log(0.2)]
    @test up.P ≈ [Inf, Inf, Inf, log(100), Inf, Inf, Inf, log(100)]
    @test all(isinf, lo.S) && all(isinf, up.S)

    # SDs outside the bounds are moved into them, fixed ones are kept
    P = NoLimits._em_project_lie(fe, :P, 1.0e-4 .* Σ)
    @test sqrt.(diag(P)) ≈ [sqrt(Σ[1, 1]), 0.1, sqrt(Σ[3, 3]), 0.2] rtol = 1.0e-10
    @test NoLimits._em_project_lie(fe, :S, Σ) === Σ
    @test !NoLimits._em_lie_closed_form(fe, :P) && NoLimits._em_lie_closed_form(fe, :S)

    # the floor and invalid input
    tiny = [1.0 0.0; 0.0 1.0e-10]
    @test_throws r"smaller sinh_width" RealPSDMatrix(tiny; scale = :cholesky_sinh)
    @test RealPSDMatrix(tiny; scale = :cholesky_sinh, sinh_width = 1.0e-3).sinh_width == 1.0e-3
    @test_throws r"sinh_width" RealPSDMatrix([1.0 0.0; 0.0 1.0]; sinh_width = 0.0)
    @test_throws r"outside" RealSDCorrelationMatrix([1.0 0.0; 0.0 4.0]; sd_upper = 1.5)
    @test_throws r"fix_sds" RealSDCorrelationMatrix([1.0 0.0; 0.0 4.0]; fix_sds = [3])
    @test_throws r"sd_lower" RealSDCorrelationMatrix([1.0 0.0; 0.0 4.0]; sd_lower = [0.1])
    specs = NoLimits._spec_map(fe)
    @test NoLimits._validate_constant_domain(:P, specs[:P], Σ) === nothing
    @test_throws r"fix_sds" NoLimits._validate_constant_domain(:P, specs[:P], 2 .* Σ)
    @test_throws r"sinh_width" NoLimits._validate_constant_domain(:S, specs[:S], Matrix(Diagonal([1.0, 1.0, 1.0, 1.0e-12])))
end

@testset "Restart check of the covariance scales" begin
    fe = @fixedEffects begin
        Ω = RealPSDMatrix(Matrix(1.0I, 3, 3); scale = :cholesky_sinh)
        C = RealPSDMatrix(Matrix(1.0I, 3, 3))
        E = RealPSDMatrix(Matrix(1.0I, 3, 3); scale = :expm)
        P = RealSDCorrelationMatrix(Matrix(1.0I, 3, 3))
        R = RealLiePSDMatrix(Matrix(1.0I, 3, 3))
        d = RealDiagonalMatrix([1.0, 1.0])
        ω = RealNumber(1.0, scale = :log)
    end
    ft, it = NoLimits.get_transform(fe), NoLimits.get_inverse_transform(fe)
    θ1 = NoLimits.get_θ0_untransformed(fe)
    targets = [[(:d, 1, false), (:d, 2, false)], [(:ω, 1, true)], nothing]
    none() = Dict{Tuple{Symbol, Int}, Float64}()
    function restart(θu, g; names = keys(θu), res = none, project = identity, tol = 1.0e-6, stuck = false)
        specs = filter(s -> s.name in names, it.specs)
        return NoLimits._cov_restart(specs, targets, res, ft, it, project, ft(θu), θu, g, tol, stuck)
    end
    # The best factor has L[2, 2] < 0 for the given entries below it.
    Ltrue = [1.0 0 0; 0.3 -0.2 0; 0.2 0.5 0.7]
    target = Ltrue * Ltrue'
    Q = Ω -> sum(abs2, Ω - target)
    Ls = [1.0 0 0; 0.3 1.0e-4 0; 0.2 0.5 0.7]
    for n in (:Ω, :C, :E, :P, :R)
        stopped, g = copy(θ1), zero(θ1)
        setproperty!(stopped, n, Ls * Ls')
        Σ = getproperty(stopped, n)
        setproperty!(g, n, 2 .* (Σ - target))
        Σnew = getproperty(it(restart(stopped, g; names = (n,))), n)
        @test Q(Σnew) < Q(Σ)
        @test cholesky(Symmetric(Matrix(Σnew))).L[3, 2] ≈ -0.5   # the entry below is flipped
        # nothing to gain: a zero gradient
        @test restart(stopped, zero(g); names = (n,)) === nothing
        # a fit that did not converge moves an entry near zero anyway, and only that one
        kicked = restart(stopped, zero(g); names = (n,), stuck = true)
        @test getproperty(it(kicked), n) ≈ (L = [1.0 0 0; 0.3 0.1 * hypot(0.3, 1.0e-4) 0; 0.2 0.5 0.7]; L * L') rtol = 1.0e-6
    end
    # effect 2 (G L)[p, p] δ + G[p, p] δ² of a change of L[p, p] by δ, exact for a linear function of Σ
    G = [0.4 -0.2 0.1; -0.2 0.3 0.6; 0.1 0.6 -0.5]
    L, δ = [1.0 0 0; 0.3 0.1 0; 0.2 0.5 0.7], -0.25
    Lδ = L + δ * [0 0 0; 0 1 0; 0 0 0]
    @test dot(G, Lδ * Lδ' - L * L') ≈ 2 * (G * L)[2, 2] * δ + G[2, 2] * δ^2 rtol = 1.0e-12

    # SDs far below the size that the data resolve go to 10 % of it, where the gradient shows a gain
    small, g = copy(θ1), zero(θ1)
    small.C .*= 1.0e-8
    small.d .= [1.0e-8, 1.0]
    small.ω = 1.0e-4
    g.C .= -1.0e3 .* Matrix(1.0I, 3, 3)
    g.d .= -1.0e3
    g.ω = -1.0e3 * 2 * small.ω      # dF/dω = 2ω dF/dω²
    res() = merge(Dict((:C, p) => 0.5 for p in 1:3), Dict((:d, 1) => 0.5, (:d, 2) => 0.5, (:ω, 1) => 0.5))
    θnew = it(restart(small, g; res))
    @test θnew.C ≈ 0.05^2 * I rtol = 1.0e-10
    @test θnew.d ≈ [0.05^2, 1.0] rtol = 1.0e-10
    @test θnew.ω ≈ 0.05 rtol = 1.0e-10
    @test restart(small, -1 .* g; res) === nothing                                  # the gradient points to zero
    @test restart(small, zero(g); res = () -> error("not needed")) === nothing      # no curvature without a possible gain
    @test restart(small, g; res, project = _ -> ft(small)) === nothing              # the bounds undo the move

    # the information about one column of L
    rng = Xoshiro(3)
    for (m, q) in ((7, 3), (2, 3))   # with fewer observations than effects H is singular
        J, L, R = randn(rng, m, q), Matrix(cholesky(_rand_spd(q, rng)).L), Diagonal(0.1 .+ rand(rng, m))
        H = J' * (R \ J)
        for p in 1:q
            L0 = copy(L)
            L0[:, p] .= 0
            V0 = J * L0 * L0' * J' + R
            M = J' * (V0 \ J)
            @test NoLimits._col_info(H, L, p) ≈ M[p, p] rtol = 1.0e-9
            # the likelihood depends on L[p, p] on the scale 1 / √M[p, p]
            Lδ = copy(L0)
            Lδ[p, p] = 1 / sqrt(M[p, p])
            @test logdet(J * Lδ * Lδ' * J' + R) - logdet(V0) ≈ log(2) rtol = 1.0e-8
        end
    end
end

@testset "cholesky_sinh and partial_correlation as random-effect covariance" begin
    using DataFrames

    psd_model(Ω0, sc) = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            b = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
            Ω = RealPSDMatrix(Ω0; scale = sc)
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + η[1] + (b + η[2]) * t, σ)
        end
    end
    sd_model(Ω0, fixed, up) = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            b = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
            Ω = RealSDCorrelationMatrix(Ω0; fix_sds = fixed, sd_upper = up, calculate_se = true)
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + η[1] + (b + η[2]) * t, σ)
        end
    end
    lie_model(Ω0) = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            b = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
            Ω = RealLiePSDMatrix(Ω0)
        end
        @randomEffects begin
            η = RandomEffect(MvNormal(zeros(2), Ω); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + η[1] + (b + η[2]) * t, σ)
        end
    end
    # a scalar SD, a variance and a vector of SDs; the data have no variation in the last effect
    diag_model(s) = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            b = RealNumber(0.5)
            σ = RealNumber(0.3, scale = :log)
            ω = RealNumber(s, scale = :log)
            v = RealDiagonalMatrix([s^2])
            w = RealVector([s], scale = [:log])
        end
        @randomEffects begin
            η = RandomEffect(Normal(a, ω); column = :ID)
            κ = RandomEffect(MvNormal([b], Diagonal(v)); column = :ID)
            ζ = RandomEffect(MvNormal([0.0], w); column = :ID)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(η + κ[1] * t + ζ[1] * t^2, σ)
        end
    end
    rng = Xoshiro(1)
    C = cholesky([1.0 0.8; 0.8 1.0]).L
    df = DataFrame(ID = Int[], t = Float64[], y = Float64[])
    for i in 1:60
        e = C * randn(rng, 2)
        for t in 0:0.5:3
            push!(df, (i, t, 1 + e[1] + (0.5 + e[2]) * t + 0.3 * randn(rng)))
        end
    end
    data(m) = DataModel(m, df; primary_id = :ID, time_col = :t)
    fit(m, method = NoLimits.FOCEI()) = fit_model(data(m), method; rng = Xoshiro(1))
    Ωhat(res) = Matrix(NoLimits.get_params(res; scale = :untransformed).Ω)

    ref = fit(psd_model([0.3 0.0; 0.0 0.3], :cholesky))
    # the second start has L[1, 1] at the floor and the wrong sign of the entry below it
    L = [1.01e-4 0.0; -1.0 0.6]
    for Ω0 in ([0.3 0.0; 0.0 0.3], L * L')
        res = fit(psd_model(Ω0, :cholesky_sinh))
        @test NoLimits.get_converged(res)
        @test NoLimits.get_objective(res) ≈ NoLimits.get_objective(ref) atol = 1.0e-4
        @test Ωhat(res) ≈ Ωhat(ref) rtol = 1.0e-2
    end

    # from SDs far too small every scale reaches the optimum, also with a constant next to it
    tiny = 1.0e-8 .* [0.3 0.0; 0.0 0.3]
    models = (psd_model(tiny, :cholesky), psd_model(tiny, :expm), lie_model(tiny), sd_model(tiny, Int[], Inf))
    for m in models, method in (NoLimits.FOCEI(), NoLimits.Laplace())
        res = fit(m, method)
        @test NoLimits.get_converged(res)
        @test NoLimits.get_objective(res) ≈ NoLimits.get_objective(ref) atol = 1.0e-3
    end
    σ̂ = NoLimits.get_params(ref; scale = :untransformed).σ
    res = fit_model(data(models[1]), NoLimits.FOCEI(); constants = (; σ = σ̂), rng = Xoshiro(1))
    @test NoLimits.get_objective(res) ≈ NoLimits.get_objective(ref) atol = 1.0e-3
    # diagonal covariances
    dmd = data(diag_model(0.5))
    kinds = Dict(:ω => :log, :v => :log, :w => :log, :a => :identity, :b => :identity, :σ => :log)
    targets = NoLimits._cov_targets(dmd, NoLimits.get_θ0_untransformed(NoLimits.get_fixed(NoLimits.get_model(dmd))), kinds)
    @test collect(targets) == [[(:ω, 1, true)], [(:v, 1, false)], [(:w, 1, true)]]
    best = NoLimits.get_objective(fit(diag_model(0.5)))
    @test NoLimits.get_objective(fit(diag_model(5.0e-4))) ≈ best atol = 1.0e-2

    # SDs fixed at the free estimate do not change the optimum
    v = diag(Ωhat(ref))
    both = fit(sd_model(Matrix(Diagonal(v)), [1, 2], Inf))
    @test diag(Ωhat(both)) ≈ v rtol = 1.0e-14
    @test NoLimits.get_objective(both) ≈ NoLimits.get_objective(ref) atol = 1.0e-4
    @test Ωhat(both) ≈ Ωhat(ref) rtol = 1.0e-3

    # one fixed SD and one at its bound, in every kind of estimator
    m = sd_model([0.81 0.0; 0.0 0.25], [1], [Inf, 0.7])
    con = fit(m)
    @test Ωhat(con)[1, 1] ≈ 0.81 rtol = 1.0e-14
    @test Ωhat(con)[2, 2] ≈ 0.49 rtol = 1.0e-6
    @test NoLimits.get_objective(con) > NoLimits.get_objective(ref)
    for method in (NoLimits.SAEM(maxiters = 100), NoLimits.MCEM(maxiters = 15))
        Ω = Ωhat(fit(m, method))
        @test Ω[1, 1] ≈ 0.81 rtol = 1.0e-12
        @test Ω[2, 2] <= 0.49 * (1 + 1.0e-8)
        @test Ω ≈ Ωhat(con) atol = 0.08
    end

    uq = compute_uq(both; method = :wald, n_draws = 200, rng = Xoshiro(1))
    names = get_uq_parameter_names(uq)
    @test :Ω_2_1 in names && !(:Ω_1_1 in names) && !(:Ω_2_2 in names)
    se = sqrt(get_uq_vcov(uq; scale = :natural)[(k = findfirst(==(:Ω_2_1), names); k), k])
    @test 0 < se < 0.3

    @test_throws r"fix_sds" NoLimits._turing_priors(NoLimits.get_fixed(m), [:Ω])
end
