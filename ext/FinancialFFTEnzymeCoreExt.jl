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
    e = FinancialFFT.exp_lane(real(z))
    s, c = FinancialFFT.sincos_lane(imag(z))
    return e, s, c
end
function EnzymeRules.forward(config::EnzymeRules.FwdConfig, ::Const{typeof(FinancialFFT.exp_mod)}, ::Type{<:Annotation}, z::Annotation{<:Complex{<:IEEEFloat}})
    e, s, c = exp_mod_parts(z.val)
    y = e * c
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? y : nothing
    W = Val(EnzymeRules.width(config))
    dys = z isa Const ? ntuple(_ -> zero(y), W) : lanewise(dz -> e * muladd(c, real(dz), -s * imag(dz)), lanes(config, z.dval))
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
    ȳs = lanewise(d -> d.val, lanes(config, dret))
    z̄s = lanewise(ȳ -> complex(ȳ * e * c, -ȳ * e * s), ȳs)
    return (EnzymeRules.width(config) == 1 ? only(z̄s) : z̄s,)
end

# The exponents (D-039), one argument or the element of a grid, from the value and the derivatives that every back-end uses. They are holomorphic in each argument: the cotangent of an argument is conj(∂) times that of the result. For
# plain numbers only: the cotangent of a dual number is not a product of dual numbers.
const Exponent = Union{typeof(FinancialFFT.exponent_at), typeof(FinancialFFT.exponent_lane)}
exponent_partials(f, args) = FinancialFFT.value_and_partials(f.val, map(a -> a.val, args)...)
exponent_tangent(∂, x::Const, lane) = zero(∂)
exponent_tangent(∂, x, lane) = ∂ * lane(x.dval)
function EnzymeRules.forward(config::EnzymeRules.FwdConfig, func::Const{<:Exponent}, ::Type{<:Annotation}, f::Const, imv::Annotation{<:Complex{<:IEEEFloat}}, numbers::Vararg{Annotation{<:Union{IEEEFloat, Integer}}})
    args = (imv, numbers...)
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? func.val(f.val, map(a -> a.val, args)...) : nothing
    ψ, ∂... = exponent_partials(f, args)
    W = EnzymeRules.width(config)
    dψs = ntuple(i -> sum(map((∂ⱼ, x) -> exponent_tangent(∂ⱼ, x, d -> W == 1 ? d : d[i]), ∂, args)), Val(W))
    EnzymeRules.needs_primal(config) || return unlanes(config, dψs)
    return W == 1 ? Duplicated(ψ, only(dψs)) : BatchDuplicated(ψ, dψs)
end
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, func::Const{<:Exponent}, ::Type{<:Active}, f::Const, imv::Annotation{<:Complex{<:IEEEFloat}}, numbers::Vararg{Annotation{<:Union{IEEEFloat, Integer}}})
    ψ, ∂... = exponent_partials(f, (imv, numbers...))
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? ψ : nothing, nothing, ∂)
end
# A constant result (a derivative in the spot alone): the value, and no cotangent for the arguments.
function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfig, func::Const{<:Exponent}, ::Type{<:Const}, f::Const, imv::Annotation{<:Complex{<:IEEEFloat}}, numbers::Vararg{Annotation{<:Union{IEEEFloat, Integer}}})
    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? func.val(f.val, imv.val, map(a -> a.val, numbers)...) : nothing, nothing, nothing)
end
exponent_cotangent(x::Const, ∂, ψ̄s, config) = nothing
exponent_cotangent(x::Active, ∂, ψ̄s, config) = unlanes(config, lanewise(ψ̄ -> project_as(x.val, conj(∂) * ψ̄), ψ̄s))
project_as(::Real, x̄) = real(x̄)
project_as(::Complex, x̄) = x̄
function EnzymeRules.reverse(config::EnzymeRules.RevConfig, func::Const{<:Exponent}, dret, ∂, f::Const, imv::Annotation{<:Complex{<:IEEEFloat}}, numbers::Vararg{Annotation{<:Union{IEEEFloat, Integer}}})
    ψ̄s = lanewise(d -> d.val, lanes(config, dret))
    return (nothing, map((x, ∂ⱼ) -> exponent_cotangent(x, ∂ⱼ, ψ̄s, config), (imv, numbers...), ∂)...)
end
function EnzymeRules.reverse(config::EnzymeRules.RevConfig, func::Const{<:Exponent}, ::Type{<:Const}, ::Nothing, f::Const, imv::Annotation{<:Complex{<:IEEEFloat}}, numbers::Vararg{Annotation{<:Union{IEEEFloat, Integer}}})
    return (nothing, map(x -> exponent_cotangent(x, zero(imv.val), ntuple(_ -> zero(imv.val), Val(EnzymeRules.width(config))), config), (imv, numbers...))...)
end

# Enzyme cannot differentiate through the FFTW plans (foreign calls). Both transforms of the pricers are linear maps y = L x:
# the tangent is L ẋ, with one plan for the primal and every tangent, and the adjoint adds Lᵀ ȳ to the cotangent of x.
const ComplexVector = Vector{<:Complex{<:IEEEFloat}}
lanes(config, shadow) = EnzymeRules.width(config) == 1 ? (shadow,) : shadow
unlanes(config, shadows) = EnzymeRules.width(config) == 1 ? only(shadows) : shadows
# Not map: over a tuple of 32 or more its result is not inferred, and Enzyme rejects the rule.
lanewise(f::F, xs::NTuple{N, Any}) where {F, N} = ntuple(b -> f(xs[b]), Val(N))
# With set_runtime_activity an array whose activity is known only at run time comes as Duplicated. Where it is constant its
# shadow is the array itself: not a tangent, and not to be written (that would change the values of the caller).
constant_lane(config, x, dx) = EnzymeRules.runtime_activity(config) && dx === x.val

function linear_forward(config, x, plan)
    y = EnzymeRules.needs_primal(config) || x isa Const ? plan * x.val : nothing
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? y : nothing
    dys = x isa Const ? ntuple(_ -> zero(y), Val(EnzymeRules.width(config))) : lanewise(dx -> constant_lane(config, x, dx) ? zero(plan * dx) : plan * dx, lanes(config, x.dval))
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
