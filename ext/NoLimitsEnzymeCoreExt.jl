module NoLimitsEnzymeCoreExt

using NoLimits
using EnzymeCore: EnzymeCore, EnzymeRules

# The CT-HMM spectral gap only selects a branch and is computed on primal values; its
# LAPACK `eigvals` has no Enzyme rule, so Enzyme runs it as a constant.
EnzymeRules.inactive(::typeof(NoLimits._ct_hmm_spectral_gap), args...) = nothing

# Parameter formula times (#568): the extra solver stops and the slope of the first-order
# read are constants of the differentiated solve.
EnzymeRules.inactive(::typeof(NoLimits._ll_ptime_prob), args...) = nothing
EnzymeRules.inactive(::typeof(NoLimits._de_slope), args...) = nothing

# Slopes of the masses of censored and truncated outcomes, multiplied by `p - p0 = 0`.
EnzymeRules.inactive(::typeof(NoLimits._cdf_slopes), args...) = nothing

NoLimits._nl_within_enzyme(::Nothing) = EnzymeCore.within_autodiff()

# `augmented_primal` runs only in reverse mode; forward mode keeps the `false` body.
EnzymeRules.augmented_primal(
    config, ::EnzymeCore.Const{typeof(NoLimits._nl_reverse_probe)}, ::Type{<:EnzymeCore.Const}
) = EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? true : nothing, nothing, nothing)
EnzymeRules.reverse(
    config, ::EnzymeCore.Const{typeof(NoLimits._nl_reverse_probe)}, ::Type{<:EnzymeCore.Const}, tape
) = ()

# Enzyme's own reverse rule for `vcat`/`hcat` of scalars of mixed types returns a zero
# cotangent for `Dual` entries and fails on `Float64(::Dual)` for the others (#709). The
# adjoint of `convert(Dual, x)` is the value part.
_dual_cotangent(::Type{T}, r::T) where {T <: NoLimits.ForwardDiff.Dual} = r
_dual_cotangent(::Type{T}, r::T) where {T <: AbstractFloat} = r
_dual_cotangent(::Type{T}, r::AbstractFloat) where {T <: AbstractFloat} = T(r)
_dual_cotangent(::Type{T}, r::NoLimits.ForwardDiff.Dual) where {T <: Union{AbstractFloat, NoLimits.ForwardDiff.Dual}} =
    _dual_cotangent(T, NoLimits.ForwardDiff.value(r))
_dual_cotangent(::Type{T}, r) where {T} = zero(T)

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfig, ::EnzymeCore.Const{typeof(Base.hvcat_fill!)}, ::Type{RT}, _,
        out::EnzymeCore.Annotation{AT}, inp::EnzymeCore.Active{BT}
    ) where {RT, AT <: Array{<:NoLimits.ForwardDiff.Dual}, BT <: Tuple}
    function pull(da)
        # runtime activity: a constant array has itself as shadow
        da === out.val && return map(zero, inp.val)
        nc = size(da, 2)
        return ntuple(Val(fieldcount(BT))) do k
            i, j = fldmod1(k, nc)
            r = da[i, j]
            da[i, j] = zero(r)
            _dual_cotangent(fieldtype(BT, k), r)
        end
    end
    out isa EnzymeCore.Const && return (nothing, map(zero, inp.val))
    return (nothing, EnzymeRules.width(config) == 1 ? pull(out.dval) : map(pull, out.dval))
end

# Bare or plain-Reverse AutoEnzyme fails with EnzymeRuntimeActivityError on NoLimits
# objectives; other modes and explicit annotations are kept (#432).
function NoLimits._normalize_enzyme_adtype(
        ad::NoLimits.Optimization.AutoEnzyme{M, A}, duplicated::Bool
    ) where {M, A}
    mode = ad.mode
    if mode === nothing || (mode isa EnzymeCore.ReverseMode && !EnzymeCore.runtime_activity(mode))
        mode = EnzymeCore.set_runtime_activity(mode === nothing ? EnzymeCore.Reverse : mode)
    end
    annotation = duplicated && A === Nothing ? EnzymeCore.Duplicated : A
    return NoLimits.Optimization.AutoEnzyme(; mode, function_annotation = annotation)
end

end
