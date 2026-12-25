# Precompilation of the model-independent outer-optimizer glue (#408), and of a `Laplace` and a
# `SAEM` fit of a small model.
#
# The outer objectives of Laplace/FOCEI, the SAEM/MCEM numeric M-step and VEM are handed to
# Optimization.jl through the type-erased `_ErasedObjective`/`_ErasedGradient`/
# `_ErasedValueGradient` wrappers (common.jl), so the `OptimizationFunction`,
# `OptimizationProblem`, `OptimizationCache`, the OptimizationOptimJL callback closure,
# `Optim.optimize` and `build_solution` have the same types for every model. The workload
# below runs that glue once on a trivial erased objective while the package image is
# generated, so the compiled code is cached in it instead of being compiled on the first
# fit. The optimizers and `solve` keywords are taken from the default-constructed methods,
# so their types are the ones `fit_model` uses with default settings. It runs only during
# precompilation and never makes precompilation fail; `strict = true` rethrows (tests).

using PrecompileTools: @compile_workload, @setup_workload

function _pc_erased_optf(adtype; hess_prototype = nothing)
    return OptimizationFunction(
        _ErasedObjective((x, p) -> sum(abs2, x .- 0.5)), adtype;
        grad = _ErasedGradient((G, x, p) -> (G .= 2 .* (x .- 0.5); nothing)),
        fg = _ErasedValueGradient(
            (G, x, p) -> begin
                G .= 2 .* (x .- 0.5)
                return sum(abs2, x .- 0.5)
            end
        ),
        hess_prototype
    )
end

# One outer solve per (optimizer, keywords, bounds) combination, built as at the fit sites:
# `OptimizationProblem(optf, z0)` or `OptimizationProblem(optf, z0; lb, ub)` with
# `Vector{Float64}` start and bounds, then `Optimization.solve(prob, opt; kwargs...)`.
function _pc_outer_solve(optf, opt, kw::NamedTuple, bounded::Bool, remake_too::Bool)
    z0 = [1.0, -1.0]
    prob = bounded ? OptimizationProblem(optf, z0; lb = [-2.0, -2.0], ub = [2.0, 2.0]) :
        OptimizationProblem(optf, z0)
    sol = Optimization.solve(prob, opt; kw...)
    if remake_too   # VEM refinement solves `remake(rprob; u0 = xs)`
        sol = Optimization.solve(remake(prob; u0 = Vector{Float64}(sol.u)), opt; kw...)
    end
    # Post-solve accesses made by the fit functions.
    niter = hasproperty(sol, :stats) && hasproperty(sol.stats, :iterations) ?
        sol.stats.iterations : missing
    raw = hasproperty(sol, :original) ? sol.original : sol
    ok = sol.retcode == SciMLBase.ReturnCode.Success
    return (sol.u, sol.objective, niter, raw, ok)
end

function _pc_try(f, strict::Bool)
    try
        f()
    catch
        strict && rethrow()
    end
    return nothing
end

# Solves of one numerical ODE model for the numbers of partials that Laplace, FOCEI and SAEM use:
# n active random effects, m active ODE parameters.
const _PC_WIDTHS = [
    (); [(n,) for n in 1:7]; [(n, n) for n in 1:4]; [(m, 1, 1) for m in 1:7]; [(n, m) for n in 1:4 for m in n:(n + 3) if m != n]
]
const _PC_STIFF_WIDTHS = [(), (3,), (2, 2), (3, 3)]
function _pc_ode_solves(dm)
    θ = get_θ0_untransformed(get_fixed(get_model(dm)))
    cache = _build_ll_cache_single(dm; force_saveat = true)
    stiff = _build_ll_cache_single(dm; force_saveat = true, alg = _DefaultODEAlg(true, nothing))
    _loglikelihood_individual(dm, 1, θ, _build_mean_eta(dm, θ)[1], cache)
    prob = cache.prob_templates[1]
    # `p = [k, c]`: with a large `k` and a small `c` the stiff method runs, which compiles its dynamic calls
    for (c, widths, p) in ((cache, _PC_WIDTHS, prob.p), (stiff, _PC_STIFF_WIDTHS, prob.p .* [10.0, 1.0e-3])), w in widths
        T = _solve_dual(w...)
        sol = _ll_ode_solve_baked(c, _ll_solver_prob(prob, T.(prob.u0), T.(p)), _ErasedReset(nothing))
        SciMLBase.successful_retcode(sol) && (c === cache || sol.stats.njacs > 0) || error("workload solve $w failed")
    end
    return nothing
end

function _precompile_workload(; strict::Bool = false)
    # Laplace and FOCEI: default outer LBFGS, `(; maxiters, reltol)`, with and without bounds
    # (with bounds OptimizationOptimJL wraps the optimizer in `Fminbox`).
    for M in (Laplace, FOCEI)
        _pc_try(strict) do
            m = M()
            optf = _pc_erased_optf(m.adtype; hess_prototype = _hess_prototype(m.optimizer))
            _pc_outer_solve(optf, m.optimizer, m.optim_kwargs, false, false)
            _pc_outer_solve(optf, m.optimizer, m.optim_kwargs, true, false)
            # the two phases of the default (a quartic, so that LBFGS does not end before the second)
            f(z) = sum(z .^ 4 .+ z .^ 2 .* (1:2))
            g(z) = 4 .* z .^ 3 .+ 2 .* z .* (1:2)
            optf = OptimizationFunction(
                _ErasedObjective((x, p) -> f(x)), m.adtype;
                grad = _ErasedGradient((G, x, p) -> (G .= g(x); nothing)),
                fg = _ErasedValueGradient((G, x, p) -> (G .= g(x); f(x))),
                hess_prototype = _hess_prototype(m.optimizer)
            )
            prob = OptimizationProblem(optf, [6.0, -4.0])
            _newton_end_solve(
                (cb, u) -> Optimization.solve(remake(prob; u0 = u), m.optimizer; m.optim_kwargs..., callback = cb),
                (G, z) -> optf.fg(G, z, nothing), prob.u0, 1000
            )
        end
    end
    # VEM: its own default LBFGS and keywords and its Hessian prototype; main solve and
    # `remake`d refinement solve.
    _pc_try(strict) do
        m = VEM()
        optf = _pc_erased_optf(m.adtype; hess_prototype = _hess_prototype(m.optimizer))
        _pc_outer_solve(optf, m.optimizer, m.optim_kwargs, false, true)
        _pc_outer_solve(optf, m.optimizer, m.optim_kwargs, true, true)
        # joint solve with the gain stop (a refinement follows)
        kw = merge(m.optim_kwargs, (; callback = _VEMGainStop(get(m.optim_kwargs, :callback, Returns(false)))))
        _pc_outer_solve(optf, m.optimizer, kw, false, false)
        _pc_outer_solve(optf, m.optimizer, kw, true, false)
        # BayesVEM: both stages (bounds are not passed to the optimizer)
        kw = merge(m.optim_kwargs, (; callback = _BVGainStop(Returns(false), Float64[], false, false)))
        _pc_outer_solve(optf, m.optimizer, kw, false, false)
    end
    # its nodes and scales
    _pc_try(strict) do
        rng = Random.Xoshiro(1)
        _bv_point_nodes(rng, 2, [1, 2, 3])
        _bv_nodes(rng, 2, [1, 2, 3], _BV_NODES)
        H = [2.0 1.0; 1.0 2.0]
        E = eigen(Symmetric(_bv_decorrelate!(H, trues(2))))
        _bv_inv_root(H) * _bv_lower_root(E.vectors, E.values)
    end
    # SAEM and MCEM numeric M-step: plain LBFGS (first M-step, or bounded -> Fminbox) and
    # the LBFGS carrying the Cholesky preconditioner from `_saem_mstep_optimizer`.
    for M in (SAEM, MCEM)
        _pc_try(strict) do
            m = M()
            optf = _pc_erased_optf(m.adtype; hess_prototype = _hess_prototype(m.optimizer))
            _pc_outer_solve(optf, m.optimizer, m.optim_kwargs, false, false)
            _pc_outer_solve(optf, m.optimizer, m.optim_kwargs, true, false)
            curv = _SAEMMStepCurvature(
                [:a, :b], [2.0 0.0; 0.0 2.0], 1, Vector{Float64}[], Vector{Float64}[]
            )
            opt_pc = _saem_mstep_optimizer(m.optimizer, curv, [1.0, 1.0])
            _pc_outer_solve(optf, opt_pc, m.optim_kwargs, false, false)
        end
    end
    # Macro expansion, model builders, `DataModel` checks and the driver code of the fits that
    # are the same for every model. `eval`, so that the expansion runs here.
    _pc_try(strict) do
        m = Core.eval(
            @__MODULE__, :(
                @Model begin
                    @fixedEffects begin
                        a = RealNumber(0.3)
                        ω = RealNumber(0.3, scale = :log)
                        σ = RealNumber(0.4, scale = :log)
                    end
                    @covariates begin
                        t = Covariate()
                    end
                    @randomEffects begin
                        η = RandomEffect(Normal(0.0, ω); column = :ID)
                    end
                    @DifferentialEquation begin
                        D(x1) ~ -a * exp(η) * x1
                    end
                    @initialDE begin
                        x1 = 1.0
                    end
                    @formulas begin
                        y ~ Normal(x1(t), σ)
                    end
                end
            )
        )
        df = DataFrame(ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0], y = [1.0, 0.7, 1.1, 0.8])
        with_logger(ConsoleLogger(IOBuffer())) do    # compiles the printing of the notes as well
            dm = Base.invokelatest(DataModel, m, df; primary_id = :ID, time_col = :t)
            for method in (Laplace(), SAEM(; progress = false))
                res = Base.invokelatest(fit_model, dm, method; rng = Xoshiro(1))
                # Laplace only: SAEM would store a FOCEI gradient and Hessian of this one model
                method isa Laplace && Base.invokelatest(compute_uq, res; method = :wald, n_draws = 10)
            end
        end
        empty!(_warned_numeric_re_group_cols)   # else the image holds the note back in every session
    end
    # Numerically solved ODE models (saturable elimination), without and with a later dose.
    _pc_try(strict) do
        m = Core.eval(
            @__MODULE__, :(
                @Model begin
                    @fixedEffects begin
                        a = RealNumber(0.0)
                        b = RealNumber(0.5, scale = :log)
                        ω = RealNumber(0.3, scale = :log)
                        σ = RealNumber(0.4, scale = :log)
                    end
                    @covariates begin
                        t = Covariate()
                    end
                    @randomEffects begin
                        η = RandomEffect(Normal(a, ω); column = :ID)
                    end
                    @preDifferentialEquation begin
                        k = exp(η)
                        c = b
                    end
                    @DifferentialEquation begin
                        D(x1) ~ -k * x1 / (c + x1)
                    end
                    @initialDE begin
                        x1 = 1.0
                    end
                    @formulas begin
                        y ~ Normal(x1(t), σ)
                    end
                end
            )
        )
        df = DataFrame(
            ID = repeat(1:3; inner = 4), t = repeat([0.0, 0.5, 1.0, 2.0], 3), EVID = repeat([0, 0, 1, 0], 3),
            AMT = repeat([0.0, 0.0, 1.0, 0.0], 3), RATE = 0.0, CMT = 1,
            y = [1.0, 0.7, missing, 0.9, 1.1, 0.8, missing, 1.0, 0.9, 0.5, missing, 0.7]
        )
        Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            for dm in (
                    Base.invokelatest(DataModel, m, df; primary_id = :ID, time_col = :t, evid_col = :EVID),
                    Base.invokelatest(DataModel, m, df[df.EVID .== 0, [:ID, :t, :y]]; primary_id = :ID, time_col = :t),
                )
                Base.invokelatest(_pc_ode_solves, dm)
            end
        end
        empty!(_warned_numeric_re_group_cols)
    end
    # Closed-form ODE detection (argument types are model-independent):
    # a diagonal, a Bateman (1-cmt oral) and a nonlinear (ineligible) system.
    _pc_try(strict) do
        _cf_plan([:x], Expr[:(D(x) ~ -k * x + r)], Symbol[])
        _cf_plan(
            [:depot, :center],
            Expr[:(D(depot) ~ -ka * depot), :(D(center) ~ ka * depot - (CL / V) * center)],
            Symbol[]
        )
        _cf_plan(
            [:x], Expr[:(inp(t) = a * exp(-b * t)), :(D(x) ~ r * x * (1 - x / K) + inp(t))],
            [:inp]
        )
    end
    return nothing
end

precompile(_cf_plan, (Vector{Symbol}, Vector{Expr}, Vector{Symbol}))
precompile(_row_cut, (Vector{Symbol}, Vector{Symbol}, Vector{Set{Symbol}}, Set{Symbol}, Vector{Symbol}))

@setup_workload begin
    @compile_workload begin
        _precompile_workload()
    end
end
