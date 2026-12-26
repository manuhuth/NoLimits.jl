export compute_uq, uq_family

using Random

"""
    uq_family(method::FittingMethod) -> Symbol

Routing trait telling `compute_uq` which Wald backend a fitting method uses: `:wald_no_re`
(fixed-effects Hessian) or `:wald_re` (random-effects marginal Hessian); `:none`
(the default) means no built-in Wald UQ. A custom method embedded through `fit_method` opts
into Wald intervals by defining, for example,
`NoLimits.uq_family(::MyMethod) = :wald_re`. For a `:wald_re` method other than `Laplace`,
`FOCEI` and `GHQuadrature`, the covariance is built from a FOCEI or Laplace marginal at the
estimate: with the default `re_approx = :auto` of `compute_uq`, FOCEI unless an outcome
distribution needs Laplace (override with `re_approx` or `re_approx_method`). An
`MCEM`/`SAEM` fit that stores its Louis information uses that instead (see `compute_uq`).
This lets a custom estimator keep its own method type and still
inherit uncertainty quantification.
"""
uq_family(::FittingMethod) = :none
uq_family(::MLE) = :wald_no_re
uq_family(::MAP) = :wald_no_re
uq_family(::Pooled) = :wald_no_re
uq_family(::PooledMap) = :wald_no_re
uq_family(::Laplace) = :wald_re
uq_family(::FOCEI) = :wald_re
uq_family(::_MCEMLike) = :wald_re
uq_family(::_SAEMLike) = :wald_re
uq_family(::GHQuadrature) = :wald_re
uq_family(::VEM) = :wald_re
uq_family(::BayesVEM) = :chain
uq_family(::MCMC) = :chain
uq_family(::VI) = :chain
uq_family(::_MethodChain) = throw(ArgumentError("uq_family takes one method. The result of a chain of methods is the fit of the last one, so pass that method."))

# The leverage correction is derived for the likelihood alone: no weights, priors, penalties.
function _check_cr_fit(res::FitResult, vcov::Symbol, penalty)
    m, dm = get_method(res), get_data_model(res)
    m isa Union{MLE, Laplace, FOCEI, GHQuadrature} ||
        throw(ArgumentError("vcov = :$(vcov) is available for MLE, Laplace, FOCEI and GHQuadrature fits, not for $(nameof(typeof(m))). Use vcov = :sandwich or :hessian."))
    pen = _resolve_fit_kw(res, penalty, :penalty, NamedTuple())
    what = dm !== nothing && (dm.weights !== nothing || _has_likelihood_weights(dm)) ? "weights" :
        !isempty(pen) ? "a penalty" :
        _fit_kw(res, :extra_objective, nothing) !== nothing ? "an `extra_objective`" : return nothing
    throw(ArgumentError("vcov = :$(vcov) is not derived for fits with $(what). Use vcov = :sandwich."))
end

"""
    compute_uq(res::FitResult; method, interval, vcov, re_approx, re_approx_method,
               level, pseudo_inverse, hessian_backend, fd_abs_step, fd_rel_step,
               fd_max_tries, n_draws, mcmc_warmup, mcmc_draws, constants,
               constants_re, penalty, ode_args, ode_kwargs, serialization,
               profile_method, profile_scan_width, profile_scan_tol, profile_loss_tol,
               profile_local_alg, profile_max_iter, profile_ftol_abs, profile_kwargs,
               mcmc_method, mcmc_sampler, mcmc_turing_kwargs, mcmc_adtype,
               mcmc_fit_kwargs, rng, dm) -> UQResult

Compute uncertainty quantification for the fixed-effect parameters of a fitted model.

Five backends are supported:
- **`:wald`** – Wald intervals derived from the inverse Hessian of the objective.
- **`:chain`** – Posterior intervals from posterior draws (MCMC chains or VI posterior
  samples).
- **`:importance`** – Posterior intervals of a `BayesVEM` fit from weighted draws with the
  exact posterior density (see below).
- **`:profile`** – Profile-likelihood intervals computed via LikelihoodProfiler.jl.
- **`:mcmc_refit`** – Posterior intervals from a fresh MCMC refit of the fitted model.

# Importance weighting of `BayesVEM` fits
A `BayesVEM` fit approximates the posterior by Gaussian distributions. `method = :importance`
draws the fixed effects from a wider version of this approximation and weights every draw with
its exact posterior density. A few draws of the random effects estimate the likelihood of each
group of random effects (importance sampling squared; Tran, Scharth, Pitt & Kohn 2013,
arXiv:1309.3339). The weighted draws follow the exact posterior up to Monte Carlo error. The
proposal is adapted in up to 3 rounds.

The result holds intervals, covariance and draws, as for MCMC draws. `get_uq_diagnostics`
also reports the log evidence `log p(y)` (`log_evidence`) with its standard error
(`log_evidence_se`), and `accepted`, `khat`, `ess`, `rounds` and `random_effect_draws`.
The weights are accepted if the Pareto k-hat is below 0.7 (Vehtari et al. 2024) and at least
30 % of the draws are effective. Otherwise a warning is given: do not use the result, use
MCMC started at the fit (`method = :mcmc_refit`, with several chains).

Only the fixed effects are corrected, not the random effects. Parameters with
`calculate_se = false` are part of the weights but are not reported. `DataModel` `weights`
other than 0 and 1 are not supported; with `likelihood_weights` the log evidence is that of
the weighted likelihood. The checks cannot detect with certainty a part of the posterior that
no draw reached.

# Keyword Arguments
- `method::Symbol = :auto`: UQ backend. `:auto` selects `:chain` for MCMC, VI and `BayesVEM`
  fits and `:wald` otherwise; can also be `:wald`, `:chain`, `:importance`, `:profile`, or
  `:mcmc_refit`.
- `interval::Symbol = :auto`: interval type, validated against the resolved backend. Wald
  accepts `:auto`, `:wald`, `:normal`; chain, `:importance` and `:mcmc_refit` accept `:auto`, `:equaltail`,
  `:chain`; profile accepts `:auto`, `:profile`. Each backend implements one interval type,
  so the aliases select the backend's interval rather than a variant of it, and a
  cross-backend alias (e.g. `method=:wald, interval=:equaltail`) is an error.
- `vcov::Symbol = :auto`: covariance source for Wald UQ (`:hessian`, `:sandwich`, `:cr2` or `:cr3`).
  `:auto` uses `:sandwich` when the `DataModel` has `weights` or `likelihood_weights` and
  `:hessian` otherwise. The sandwich counts an `extra_objective` of the fit as a penalty, not
  as data (with a warning).
  With either kind of weights the inverse Hessian of the weighted objective is not a valid
  covariance, so `vcov = :hessian` and `method = :profile` (also reached through
  `interval = :profile`) throw an `ArgumentError`. Valid options there are `method = :wald`
  with `vcov = :sandwich` (or `:auto`) and, for batch `weights` only, `method = :mcmc_refit`
  and `method = :chain` for MCMC/VI/BayesVEM fits (MCMC rejects `likelihood_weights`).
  When the Hessian at the estimate is not positive definite, the Wald standard errors,
  intervals and draws of the parameters that load on its negative directions are `NaN`, for
  both choices; a warning names them and the diagnostics list them as
  `indefinite_parameters`.
  `:cr2` and `:cr3` are sandwiches corrected for the leverage of each batch, with t(N - 1)
  quantiles for N batches, for fits with few individuals. They are available for `MLE`,
  `Laplace`, `FOCEI` and `GHQuadrature` fits without weights, penalty and `extra_objective`.
- `re_approx::Symbol = :auto`: random-effects approximation of the Wald Hessian for `MCEM`/`SAEM`
  (and custom `:wald_re`) fits: `:auto` selects `FOCEI`, or `Laplace` when an outcome
  distribution has no closed-form Fisher information; `:focei` or `:laplace` select one.
  An `MCEM`/`SAEM` fit that stores its Louis information (the default) uses
  that information instead, unless `re_approx`, `re_approx_method`, `constants` or
  `constants_re` is passed; the diagnostics then report `approximation_method = :louis`
  and the estimated relative Monte Carlo error of each standard error (`louis_se_mc_rel`).
  When the stored information is not positive definite, is ill-conditioned, one of these
  relative errors exceeds 10 %, or a standard error with an estimated error of 5 to 10 %
  disagrees with the Laplace curvature stored by the fit by more than 15 %, `compute_uq`
  warns and uses the marginal Hessian of the `:auto` approximation instead (in the last two
  cases only when that Hessian is positive definite at the estimate).
- `re_approx_method`: a `Laplace` or `FOCEI` instance used for the RE approximation, or `nothing`.
- `level::Real = 0.95`: nominal coverage level for the intervals.
- `pseudo_inverse::Bool = false`: use the Moore-Penrose pseudo-inverse for singular
  Hessians (Wald only).
- `hessian_backend::Symbol = :auto`: Hessian computation backend, `:auto`, `:forwarddiff`,
  `:ad_gradient` or `:fd_gradient`. `:auto` uses `:forwarddiff` for `MLE`, `MAP`, `Pooled`,
  `PooledMap` and `GHQuadrature` fits. A Laplace/FOCEI Hessian (also the approximation for
  `MCEM`, `SAEM` and `VEM`) uses `:ad_gradient`: the exact Hessian of the marginal likelihood,
  including the dependence of the modes on the parameters. `:fd_gradient`, finite differences of the
  exact marginal gradient with the modes re-solved at every evaluation, is used for a
  `Distributions.Laplace` outcome and, with a message, where `:ad_gradient` is not available.
  `:forwarddiff` is an `ArgumentError` there, since AD of that objective holds the modes fixed.
- `fd_abs_step`, `fd_rel_step`, `fd_max_tries`: settings of `:fd_gradient`, and of the batch
  scores of `GHQuadrature` with `vcov = :sandwich`.
- `n_draws::Int = 2000`: number of Gaussian draws generated for Wald UQ, and the number of
  posterior samples drawn from a VI fit when `mcmc_draws` is not set. Chain UQ of an MCMC
  fit (and `:mcmc_refit`) uses every post-warm-up draw unless `mcmc_draws` is set.
  `:importance` uses `mcmc_draws` draws, or `n_draws` if it is not set.
- `mcmc_warmup`, `mcmc_draws`: chain-draw settings. For MCMC, warm-up and draw count;
  for VI, `mcmc_draws` is the posterior sample count (`mcmc_warmup` ignored).
- `constants`, `constants_re`, `penalty`, `ode_args`, `ode_kwargs`, `serialization`:
  forwarded to objective evaluations (default: inherit from the source fit result).
  `constants` and `penalty` are checked as in `fit_model` (names, shapes, domains,
  weights); invalid values raise an `ArgumentError`.
- `profile_method`, `profile_scan_width`, `profile_local_alg`, `profile_max_iter`,
  `profile_ftol_abs`, `profile_kwargs`: LikelihoodProfiler.jl profile-likelihood settings.
  `profile_scan_width = nothing` (default) scans per coordinate the larger of 3.0 and ten
  marginal standard errors from a finite-difference Hessian (conditional standard errors from
  the diagonal curvature when that Hessian is not positive definite), in transformed units.
- `profile_scan_tol`, `profile_loss_tol`: deprecated and ignored. They were CICO scan
  tolerances of the LikelihoodProfiler 0.x backend and have no 1.x equivalent; passing
  either warns.
- `mcmc_method`, `mcmc_sampler`, `mcmc_turing_kwargs`, `mcmc_adtype`, `mcmc_fit_kwargs`:
  MCMC backend settings.
- `dm::Union{Nothing, DataModel} = nothing`: data model for a fit made with
  `store_data_model = false`; ignored when the fit stores its own. Data that differ
  from the fitted data give a warning.
- `rng::AbstractRNG = Xoshiro(42)`: random-number generator. A fresh generator with
  this fixed seed is created per call, so repeated calls are reproducible.

# Returns
A [`UQResult`](@ref) with point estimates, intervals, covariance matrices, and draws.
"""
function compute_uq(
        res::FitResult;
        method::Union{Symbol, AbstractString} = :auto,
        interval::Union{Symbol, AbstractString} = :auto,
        vcov::Union{Symbol, AbstractString} = :auto,
        re_approx::Union{Symbol, AbstractString} = :auto,
        re_approx_method::Union{Nothing, FittingMethod} = nothing,
        level::Real = 0.95,
        pseudo_inverse::Bool = false,
        hessian_backend::Union{Symbol, AbstractString} = :auto,
        fd_abs_step::Real = 1.0e-4,
        fd_rel_step::Real = 1.0e-3,
        fd_max_tries::Int = 8,
        n_draws::Int = 2000,
        mcmc_warmup::Union{Nothing, Int} = nothing,
        mcmc_draws::Union{Nothing, Int} = nothing,
        constants::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        constants_re::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        penalty::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        ode_args::Union{Nothing, Tuple} = nothing,
        ode_kwargs::Union{Nothing, NamedTuple, AbstractDict} = nothing,
        serialization::Union{Nothing, SciMLBase.EnsembleAlgorithm} = nothing,
        profile_method::Union{Symbol, AbstractString} = :LIN_EXTRAPOL,
        profile_scan_width::Union{Nothing, Real} = nothing,
        profile_scan_tol::Union{Nothing, Real} = nothing,
        profile_loss_tol::Union{Nothing, Real} = nothing,
        profile_local_alg::Union{Symbol, AbstractString} = :LN_NELDERMEAD,
        profile_max_iter::Int = 10_000,
        profile_ftol_abs::Real = 1.0e-3,
        profile_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        mcmc_method::Union{Nothing, MCMC} = nothing,
        mcmc_sampler = nothing,
        mcmc_turing_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        mcmc_adtype = nothing,
        mcmc_fit_kwargs::Union{NamedTuple, AbstractDict} = NamedTuple(),
        rng::AbstractRNG = _default_rng(),
        dm::Union{Nothing, DataModel} = nothing
    )
    # A fit made with store_data_model = false gets its DataModel here (#473).
    if dm !== nothing && get_data_model(res) === nothing
        _check_dm_matches_fit(dm, res, "compute_uq")
        res = FitResult(
            res.method, res.result, res.summary, res.diagnostics, dm,
            res.fit_args, res.fit_kwargs
        )
    end
    constants = _as_namedtuple(constants)
    constants_re = _as_namedtuple(constants_re)
    penalty = _as_namedtuple(penalty)
    ode_kwargs = _as_namedtuple(ode_kwargs)
    profile_kwargs = _as_namedtuple(profile_kwargs)
    mcmc_turing_kwargs = _as_namedtuple(mcmc_turing_kwargs)
    mcmc_fit_kwargs = _as_namedtuple(mcmc_fit_kwargs)
    method = _as_symbol(method)
    interval = _as_symbol(interval)
    vcov = _as_symbol(vcov)
    re_approx = _as_symbol(re_approx)
    hessian_backend = _as_symbol(hessian_backend)
    profile_method = _as_symbol(profile_method)
    profile_local_alg = _as_symbol(profile_local_alg)
    for (name, v, allowed) in (
            ("vcov", vcov, (:auto, :hessian, :sandwich, _WALD_CR...)),
            ("re_approx", re_approx, (:auto, :focei, :laplace)),
            ("hessian_backend", hessian_backend, (:auto, :forwarddiff, :ad_gradient, :fd_gradient)),
        )
        v in allowed || error("$(name) must be one of $(allowed). Got :$(v).")
    end
    level_use = _validate_level(level)
    n_draws >= 1 || error("n_draws must be >= 1.")
    serialization === nothing || _check_serialization(serialization)
    _validate_uq_options(
        res; fd_abs_step = fd_abs_step,
        fd_rel_step = fd_rel_step, fd_max_tries = fd_max_tries,
        mcmc_warmup = mcmc_warmup, mcmc_draws = mcmc_draws, constants = constants,
        profile_max_iter = profile_max_iter, profile_ftol_abs = profile_ftol_abs,
        profile_scan_width = profile_scan_width, penalty = penalty
    )

    backend = if method == :auto
        if interval == :profile
            :profile
        else
            (get_result(res) isa MCMCResult || get_result(res) isa VIResult || _is_bayesvem_fit(res)) ? :chain :
                :wald
        end
    else
        method
    end
    _validate_uq_interval(backend, interval)
    if backend != :wald
        for (name, v) in (("vcov", vcov), ("re_approx", re_approx), ("hessian_backend", hessian_backend))
            v === :auto ||
                @warn "$(name) = :$(v) is ignored: only method = :wald uses it (resolved backend: :$(backend))."
        end
        re_approx_method === nothing ||
            @warn "re_approx_method is ignored: only method = :wald uses it (resolved backend: :$(backend))."
    end

    # Checked on the resolved backend, before any Hessian is formed (#437).
    dm_w = get_data_model(res)
    weighted = dm_w !== nothing && _has_likelihood_weights(dm_w)
    if weighted
        backend == :profile && throw(_weighted_uq_error("method = :profile"))
        backend == :wald && vcov == :hessian &&
            throw(_weighted_uq_error("vcov = :hessian"))
    end

    if dm_w !== nothing && _re_corr(dm_w) !== nothing
        # one batch only, so there is no sandwich estimate
        backend in (:wald, :profile) ||
            _check_re_correlation(dm_w, "compute_uq with method = :$(backend)")
        backend == :wald && (vcov in (:sandwich, _WALD_CR...) || (vcov == :auto && weighted)) &&
            _check_re_correlation(dm_w, "compute_uq with vcov = :$(vcov == :auto ? :sandwich : vcov)")
        re_approx_method isa GHQuadrature &&
            _check_re_correlation(dm_w, "compute_uq with re_approx_method = GHQuadrature")
    end

    if backend == :wald
        vcov == :auto && (vcov = weighted ? :sandwich : :hessian)
        vcov in _WALD_CR && _check_cr_fit(res, vcov, penalty)
        vcov == :sandwich && _fit_kw(res, :extra_objective, nothing) !== nothing &&
            @warn "compute_uq: vcov = :sandwich counts the fit's `extra_objective` as a penalty, not as data: it adds curvature, but no variability of the scores. If it stands for data, such as a published result, the standard errors are too small; without weights, vcov = :hessian is then the right choice."
        # every :wald_re Hessian except GHQuadrature's is a Laplace/FOCEI one
        src_w = get_method(res)
        hessian_backend === :ad_gradient && (uq_family(src_w) != :wald_re || src_w isa GHQuadrature) &&
            throw(ArgumentError("hessian_backend = :ad_gradient is the Laplace/FOCEI Hessian; $(nameof(typeof(src_w))) uses :forwarddiff (:auto)."))
        hessian_backend === :forwarddiff && uq_family(src_w) == :wald_re &&
            !(src_w isa GHQuadrature) && throw(_re_forwarddiff_error(src_w))
        # A non-finite objective means the likelihood short-circuits to a constant, which
        # gives ForwardDiff an exactly zero Hessian and hence zero standard errors (#306).
        obj_src = get_objective(res)
        isfinite(obj_src) ||
            error(
            "Wald UQ unavailable: the source fit's objective is $(obj_src), so the " *
                "estimate is not at a finite local optimum and its Hessian carries no " *
                "information. Fix the fit (check for non-finite likelihood contributions, " *
                "e.g. out-of-range data) before quantifying its uncertainty."
        )
    end

    if backend == :chain || backend == :importance
        importance = backend == :chain ? nothing :
            _bv_importance_sample(
                res; n_draws = something(mcmc_draws, n_draws), rng = rng, ode_args = ode_args,
                ode_kwargs = ode_kwargs, serialization = serialization
            )
        return _compute_uq_chain(
            res;
            level = level_use,
            constants = constants,
            mcmc_warmup = mcmc_warmup,
            mcmc_draws = mcmc_draws,
            default_draws = n_draws,
            rng = rng,
            importance = importance
        )
    elseif backend == :wald
        src_method = get_method(res)
        fam = uq_family(src_method)
        if fam == :wald_no_re
            return _compute_uq_wald_no_re(
                res;
                level = level_use,
                vcov = vcov,
                pseudo_inverse = pseudo_inverse,
                hessian_backend = hessian_backend,
                fd_abs_step = fd_abs_step,
                fd_rel_step = fd_rel_step,
                fd_max_tries = fd_max_tries,
                n_draws = n_draws,
                constants = constants,
                penalty = penalty,
                ode_args = ode_args,
                ode_kwargs = ode_kwargs,
                serialization = serialization,
                rng = rng
            )
        elseif fam == :wald_re
            return _compute_uq_wald_re(
                res;
                level = level_use,
                vcov = vcov,
                re_approx = re_approx,
                re_approx_method = re_approx_method,
                pseudo_inverse = pseudo_inverse,
                hessian_backend = hessian_backend,
                fd_abs_step = fd_abs_step,
                fd_rel_step = fd_rel_step,
                fd_max_tries = fd_max_tries,
                n_draws = n_draws,
                constants = constants,
                constants_re = constants_re,
                penalty = penalty,
                ode_args = ode_args,
                ode_kwargs = ode_kwargs,
                serialization = serialization,
                rng = rng
            )
        else
            error(
                "Wald UQ is not available for a $(typeof(src_method)) fit. Built-in support: " *
                    "MLE, MAP, Pooled, PooledMap, Laplace, FOCEI, MCEM, SAEM, GHQuadrature, VEM. A custom " *
                    "method can opt in via NoLimits.uq_family(::YourMethod) = :wald_no_re or :wald_re."
            )
        end
    elseif backend == :profile
        return _compute_uq_profile(
            res;
            level = level_use,
            constants = constants,
            constants_re = constants_re,
            penalty = penalty,
            ode_args = ode_args,
            ode_kwargs = ode_kwargs,
            serialization = serialization,
            profile_method = profile_method,
            profile_scan_width = profile_scan_width,
            profile_scan_tol = profile_scan_tol,
            profile_loss_tol = profile_loss_tol,
            profile_local_alg = profile_local_alg,
            profile_max_iter = profile_max_iter,
            profile_ftol_abs = profile_ftol_abs,
            profile_kwargs = profile_kwargs,
            rng = rng
        )
    elseif backend == :mcmc_refit
        return _compute_uq_mcmc_refit(
            res;
            level = level_use,
            constants = constants,
            constants_re = constants_re,
            penalty = penalty,
            ode_args = ode_args,
            ode_kwargs = ode_kwargs,
            serialization = serialization,
            mcmc_warmup = mcmc_warmup,
            mcmc_draws = mcmc_draws,
            mcmc_method = mcmc_method,
            mcmc_sampler = mcmc_sampler,
            mcmc_turing_kwargs = mcmc_turing_kwargs,
            mcmc_adtype = mcmc_adtype,
            mcmc_fit_kwargs = mcmc_fit_kwargs,
            rng = rng
        )
    else
        error("Unsupported UQ method $(backend). Use :auto, :wald, :chain, :importance, :profile, or :mcmc_refit.")
    end
end
