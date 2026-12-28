module FinancialFFTEnzymeCoreExt

# Enzyme support (#62). The rules live in EnzymeCore, the light interface package of Enzyme, so this extension loads
# with EnzymeCore and needs no dependency on Enzyme itself.
using FinancialFFT, FFTW
using EnzymeCore
using EnzymeCore: EnzymeRules, Annotation, Const, Active, Duplicated, BatchDuplicated
using Base: IEEEFloat

# Enzyme, like ReverseDiff and Mooncake, ignores ChainRulesCore.@ignore_derivatives and the marks of ChainRules: the
# constants for differentiation of the package are inactive, so that Enzyme neither differentiates them nor keeps shadows
# for the arrays they return. The list, and what is left out of it here, is in src/01_hooks/constants.jl (#166).
for f in setdiff(FinancialFFT.CONSTANTS, FinancialFFT.NOT_ENZYME)
    @eval EnzymeRules.inactive(::$(typeof(f)), args...) = nothing
end

# exp_mod(z) = exp(Re z) cos(Im z), the integrand of the Lewis options, with one exp and one sincos per node for the value
# and the derivatives, as ForwardDiff computes them: Enzyme's own rules call exp, cos and sin separately. The derivative
# is e (cos dRe - sin dIm), and the adjoint of a real cotangent ȳ is ȳ e (cos - i sin) (∂/∂Re + i ∂/∂Im). Zero, with its
# derivatives, where exp_or_zero is.
function exp_mod_parts(z)
    e = FinancialFFT.exp_or_zero(real(z))
    s, c = sincos(imag(z))
    return e, s, c
end
function EnzymeRules.forward(config::EnzymeRules.FwdConfig, ::Const{typeof(FinancialFFT.exp_mod)}, ::Type{<:Annotation}, z::Annotation{<:Complex{<:IEEEFloat}})
    e, s, c = exp_mod_parts(z.val)
    y = e * c
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? y : nothing
    W = Val(EnzymeRules.width(config))
    dys = z isa Const ? ntuple(_ -> zero(y), W) : map(dz -> e * muladd(c, real(dz), -s * imag(dz)), lanes(config, z.dval))
    EnzymeRules.needs_primal(config) || return unlanes(config, dys)
    return EnzymeRules.width(config) == 1 ? Duplicated(y, only(dys)) : BatchDuplicated(y, dys)
end
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, ::Const{typeof(FinancialFFT.exp_mod)}, ::Type{<:Active}, z::Annotation{<:Complex{<:IEEEFloat}})
    e, s, c = exp_mod_parts(z.val)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? e * c : nothing, nothing, (e, s, c))
end
function EnzymeRules.reverse(config::EnzymeRules.RevConfig, ::Const{typeof(FinancialFFT.exp_mod)}, dret, tape, z::Annotation{<:Complex{<:IEEEFloat}})
    z isa Active || return (nothing,)
    e, s, c = tape
    ȳs = dret isa Active ? (dret.val,) : map(d -> d.val, dret)
    z̄s = map(ȳ -> complex(ȳ * e * c, -ȳ * e * s), ȳs)
    return (EnzymeRules.width(config) == 1 ? only(z̄s) : z̄s,)
end

# Enzyme cannot differentiate through the FFTW plans (foreign calls). Both transforms of the pricers are linear maps y = L x:
# the tangent is L ẋ, with one plan for the primal and every tangent, and the adjoint adds Lᵀ ȳ to the cotangent of x.
const ComplexVector = Vector{<:Complex{<:IEEEFloat}}
lanes(config, shadow) = EnzymeRules.width(config) == 1 ? (shadow,) : shadow
unlanes(config, shadows) = EnzymeRules.width(config) == 1 ? only(shadows) : shadows
# With set_runtime_activity an array whose activity is known only at run time comes as Duplicated. Where it is constant its
# shadow is the array itself: not a tangent, and not to be written (that would change the values of the caller).
constant_lane(config, x, dx) = EnzymeRules.runtime_activity(config) && dx === x.val

function linear_forward(config, x, plan)
    y = EnzymeRules.needs_primal(config) || x isa Const ? plan * x.val : nothing
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? y : nothing
    dys = x isa Const ? map(_ -> zero(y), ntuple(identity, Val(EnzymeRules.width(config)))) : map(dx -> constant_lane(config, x, dx) ? zero(plan * dx) : plan * dx, lanes(config, x.dval))
    EnzymeRules.needs_primal(config) || return unlanes(config, dys)
    return EnzymeRules.width(config) == 1 ? Duplicated(y, only(dys)) : BatchDuplicated(y, dys)
end

function linear_augmented_primal(config, x, map_x)
    y = map_x(x.val)
    dys = EnzymeRules.needs_shadow(config) ? ntuple(_ -> zero(y), Val(EnzymeRules.width(config))) : nothing
    shadow = isnothing(dys) ? nothing : unlanes(config, dys)
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? y : nothing, shadow, dys)
end

function linear_reverse!(config, dys, x, adjoint)
    (isnothing(dys) || x isa Const) && return nothing
    for (dx, dy) in zip(lanes(config, x.dval), dys)
        constant_lane(config, x, dx) || (dx .+= adjoint(dy))
        fill!(dy, zero(eltype(dy)))
    end
    return nothing
end

# brfft_mod (the FFT density): the output is real, and the adjoint is brfft_adjoint, an rfft with weights 1, 2, …, 2, 1.
# The transform is its length, or the plans a pricing plan keeps (#94).
const Transform = Union{Int, FinancialFFT.RealTransform}
function EnzymeRules.forward(config::EnzymeRules.FwdConfig, ::Const{typeof(FinancialFFT.brfft_mod)}, ::Type{<:Annotation}, x::Annotation{<:ComplexVector}, transform::Const{<:Transform})
    return linear_forward(config, x, FinancialFFT.brfft_plan(x.val, transform.val))
end
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, ::Const{typeof(FinancialFFT.brfft_mod)}, ::Type{<:Annotation}, x::Annotation{<:ComplexVector}, transform::Const{<:Transform})
    return linear_augmented_primal(config, x, v -> FinancialFFT.brfft_mod(v, transform.val))
end
function EnzymeRules.reverse(config::EnzymeRules.RevConfig, ::Const{typeof(FinancialFFT.brfft_mod)}, ::Type{<:Annotation}, dys, x::Annotation{<:ComplexVector}, transform::Const{<:Transform})
    linear_reverse!(config, dys, x, dy -> FinancialFFT.brfft_adjoint(dy, FinancialFFT.transform_length(transform.val), FinancialFFT.rfft_plan(dy, transform.val)))
    return (nothing, nothing)
end

end
