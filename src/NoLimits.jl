module NoLimits

include("Constants.jl")
include("utils/extensions.jl")
include("distributions/outcomes/_HMMUtils.jl")
include("distributions/outcomes/ContinuousTimeHMM.jl")
include("distributions/outcomes/DiscreteTimeHMM.jl")
include("distributions/outcomes/_MVHMMUtils.jl")
include("distributions/outcomes/MVDiscreteTimeHMM.jl")
include("distributions/outcomes/MVContinuousTimeHMM.jl")
include("distributions/outcomes/_OMMUtils.jl")
include("distributions/outcomes/DiscreteTimeObservedStatesMarkovModel.jl")
include("distributions/outcomes/ContinuousTimeObservedStatesMarkovModel.jl")
include("distributions/outcomes/CoarsedObservedStatesMarkoModel.jl")
include("distributions/outcomes/_HMMSimulationUtils.jl")
include("distributions/outcomes/CAR1.jl")
include("distributions/outcomes/CategoricalLogits.jl")
include("distributions/random_effects/NormalizingPlanarFlows.jl")
include("distributions/random_effects/LatentClass.jl")
include("soft_trees/SoftTrees.jl")
include("model/Parameters.jl")
include("model/MacroUtils.jl")
include("model/Helpers.jl")
include("utils/ParameterTranformations.jl")
include("utils/Splines.jl")
include("model/FixedEffects.jl")
include("utils/GeneralUtils.jl")
include("model/FFNN.jl")
include("model/Covariates.jl")
include("model/RandomEffects.jl")
include("model/PreDE.jl")
include("model/InitialDE.jl")
include("model/DifferentialEquation.jl")
include("model/crossing.jl")
include("model/Formulas.jl")
include("model/Validation.jl")
include("model/Model.jl")
include("model/EquationDisplay.jl")
include("model/closed_form_ode.jl")
include("data_model/DataModel.jl")
include("summaries/data_model_summary.jl")
include("summaries/model_summary.jl")
include("data_simulation/data_simulation.jl")
include("model/input_scaling.jl")
include("datasets/datasets.jl")
include("estimation/common.jl")
include("estimation/cdf_duals.jl")
include("estimation/re_batch.jl")
include("estimation/population_moments.jl")
include("estimation/mle.jl")
include("estimation/map.jl")
include("estimation/mcmc_types.jl")
include("estimation/laplace.jl")
include("estimation/focei.jl")
include("estimation/row_compress.jl")
include("estimation/laplace_kink.jl")
include("estimation/laplace_edge.jl")
include("estimation/laplace_nest.jl")
include("estimation/laplace_power.jl")
include("estimation/laplace_static.jl")
include("estimation/newton_end.jl")
include("estimation/cells.jl")
include("estimation/laplace_netode.jl")
include("estimation/block_arrow.jl")
include("estimation/laplace_hess.jl")
include("estimation/pooled.jl")
include("estimation/precision.jl")
include("estimation/nodes.jl")
include("estimation/remeasure.jl")
include("estimation/power_edge.jl")
include("estimation/kernel.jl")
include("estimation/ghquadrature.jl")
include("estimation/adaptive_mh.jl")
include("estimation/saemix_mh.jl")
include("estimation/mcem.jl")
include("estimation/marginal_is.jl")
include("estimation/saem.jl")
include("estimation/louis.jl")
include("estimation/vem.jl")
include("estimation/bayesvem.jl")
include("estimation/minibatch.jl")
include("estimation/hmmem.jl")
include("estimation/method_chain.jl")
include("estimation/auto_penalty.jl")
include("estimation/Multistart.jl")
include("estimation/cv.jl")
include("estimation/serialization.jl")
include("estimation/stored_code.jl")
include("estimation/identifiability.jl")
include("estimation/dev_api.jl")
include("uq/types.jl")
include("uq/common.jl")
include("uq/wald.jl")
include("uq/importance.jl")
include("uq/mcmc.jl")
include("uq/mcmc_refit.jl")
include("uq/profile.jl")
include("uq/uq.jl")
include("uq/accessors.jl")
include("summaries/fit_uq_summary.jl")
include("summaries/parameter_comparison.jl")
# Public plotting API (stub generics). Drawing methods live in the Makie extension
# (ext/NoLimitsMakieExt.jl) and load when Makie and AlgebraOfGraphics are imported alongside NoLimits (any
# Makie backend, e.g. CairoMakie, pulls in Makie). The Makie-free pieces (PlotStyle,
# PlotCache, get_residuals, build_plot_cache, and all their helpers) remain in the
# plotting/*.jl files below, in the core module.
include("plotting/plotting_api.jl")
include("plotting/plotting.jl")
include("plotting/plots.jl")
include("plotting/plotting_vpc.jl")
include("plotting/plotting_observation_distributions.jl")
include("plotting/plotting_residuals.jl")
include("plotting/plotting_random_effects.jl")
include("plotting/plotting_uq.jl")

# Homes of the methods marked with `@once` and `@light` (utils/extensions.jl).
module _Interpreted
    Base.Experimental.@compiler_options compile = min optimize = 0
end
module _Light
    Base.Experimental.@compiler_options optimize = 0
end
let once = Dict(_ONCE_METHODS), light = Dict(_LIGHT_METHODS)
    for (home, methods) in ((_Interpreted, _ONCE_METHODS), (_Light, _LIGHT_METHODS))
        # shortcut: compiled as usual before Julia 1.12, where `names` cannot list the names from `using`
        if VERSION >= v"1.12"
            Core.eval(home, :(import ..NoLimits))
            for n in names(NoLimits; all = true, imported = true, usings = true)
                if startswith(String(n), '#') || n in (:eval, :include, :NoLimits, :_Interpreted, :_Light) || !isdefined(NoLimits, n)
                    continue    # not defined: two packages export the name
                elseif home === _Light && haskey(once, n) && !haskey(light, n) && getfield(NoLimits, n) isa Function
                    # a variable, not a constant: keeps the interpreted functions out of the inference of `_Light`
                    Core.eval(home, :(global $n = NoLimits.$n))
                else
                    Core.eval(home, :(import ..NoLimits: $n))
                end
            end
        end
        foreach(m -> Core.eval(VERSION >= v"1.12" ? home : NoLimits, last(m)), methods)
    end
end
empty!(_ONCE_METHODS)
empty!(_LIGHT_METHODS)
# Precompilation workload (outer-optimizer glue, #408, and two fits of a small model); last,
# so that every method it exercises is defined.
include("precompile.jl")

end # module NoLimits
