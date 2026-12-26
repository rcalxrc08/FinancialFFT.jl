module FinancialFFTEnzymeCoreExt

# Enzyme support (#62). The rules live in EnzymeCore, the light interface package of Enzyme, so this extension loads
# with EnzymeCore and needs no dependency on Enzyme itself.
using FinancialFFT, FFTW
using EnzymeCore
using EnzymeCore: EnzymeRules, Annotation, Const, Active, Duplicated, BatchDuplicated
using Base: IEEEFloat

# Enzyme, like ReverseDiff and Mooncake, ignores ChainRulesCore.@ignore_derivatives. The quantities that the package keeps
# constant for differentiation come from these functions, which are inactive: the hooks that strip derivatives, the search
# of the Chernoff truncation range (whose value at the optimum is differentiated, the optimum itself is a constant), the
# exponential moment bounds, the parameters of the Carr-Madan methods chosen from a tolerance, their damping and weights.
EnzymeRules.inactive(::typeof(FinancialFFT.v_value_mod), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.ignore_derivatives_mod), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.chernoff_optimum), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.chernoff_optimum_and_bound), args...) = nothing
# The truncation range of the densities as a whole (CosMethod differentiates its range, #64): on Julia 1.11 Enzyme inlines the hooks
# broadcast over the tuple of its ends and differentiates them, which moves the grid of FFTDensityInverter and gives
# wrong scores without an error.
EnzymeRules.inactive(::typeof(FinancialFFT.compute_chernorff_limits), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.exponential_moment_bound), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.fft_grid), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.quadrature_grid), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.chernoff_optimum_constant), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.polished_optimum), args...) = nothing
# CosMethod: N and the optima of its range; the range itself, the frequencies and the payoff coefficients are active (#64)
EnzymeRules.inactive(::typeof(FinancialFFT.cos_bound_and_terms), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.carr_madan_damping), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.carr_madan_weights), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.density_integration_grid), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.fft_density_nodes), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.inside_range), args...) = nothing
# The constants of the pricers in functions of their own (#98, D-013): inactive, so that Enzyme neither differentiates
# them nor keeps shadows for the grids, nodes and payoff coefficients they return.
EnzymeRules.inactive(::typeof(FinancialFFT.lewis_nodes), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.lewis_float_type), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.fft_nodes), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.fft_float_type), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.plan_float_type), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.planned_method), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.planned_transform), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.difference_method), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.cos_term_indices), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.cos_first_term_flags), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.cos_density_range), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.cos_series_weights), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.constant_integration_grid), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.cos_density_strike_sums), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.log_moneyness_value), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.clenshaw_last_index), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.lagrange_stencil), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.lagrange_stencils), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.density_stencils), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.float_type), args...) = nothing
EnzymeRules.inactive(::typeof(FinancialFFT.to_float_type), args...) = nothing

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

function linear_forward(config, x, plan)
    y = EnzymeRules.needs_primal(config) || x isa Const ? plan * x.val : nothing
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? y : nothing
    dys = x isa Const ? map(_ -> zero(y), ntuple(identity, Val(EnzymeRules.width(config)))) : map(dx -> plan * dx, lanes(config, x.dval))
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
        dx .+= adjoint(dy)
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
