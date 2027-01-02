module FinancialFFTMooncakeExt

using FinancialFFT, Mooncake, FFTW
using Mooncake: CoDual, Dual, NoRData, DefaultCtx, ForwardMode, ReverseMode, primal, tangent, zero_fcodual
using Base: IEEEFloat

# Mooncake cannot differentiate through the FFTW plan (a foreigncall), so brfft_mod is a primitive.
# DenseVector: CPU arrays and CuArrays alike (#63), whose plans come from cuFFT through the same AbstractFFTs calls;
# without the rule Mooncake tries to differentiate cuFFT's plan creation, a try/catch it does not support.
const ComplexVector = DenseVector{<:Complex{<:IEEEFloat}}

# brfft_mod is linear: the tangent is brfft of the tangent, the adjoint brfft_adjoint (the output is real).
const Transform = Union{Int, FinancialFFT.RealTransform}
Mooncake.@is_primitive DefaultCtx ForwardMode Tuple{typeof(FinancialFFT.brfft_mod), ComplexVector, Transform}
function Mooncake.frule!!(::Dual{typeof(FinancialFFT.brfft_mod)}, x::Dual{<:ComplexVector}, transform::Dual{<:Transform})
    plan = FinancialFFT.brfft_plan(primal(x), primal(transform))
    return Dual(plan * primal(x), plan * tangent(x))
end

Mooncake.@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialFFT.brfft_mod), ComplexVector, Transform}
function Mooncake.rrule!!(::CoDual{typeof(FinancialFFT.brfft_mod)}, x::CoDual{<:ComplexVector}, transform::CoDual{<:Transform})
    y = FinancialFFT.brfft_mod(primal(x), primal(transform))
    dy = zero(y)
    dx = tangent(x)
    function brfft_pullback!!(::NoRData)
        dx .+= FinancialFFT.brfft_adjoint(dy, FinancialFFT.transform_length(primal(transform)), FinancialFFT.rfft_plan(dy, primal(transform)))
        return NoRData(), NoRData(), NoRData()
    end
    return CoDual(y, dy), brfft_pullback!!
end

# The zeros after the coefficients of the Carr-Madan methods, on the CPU and on the device.
Mooncake.@from_rrule DefaultCtx Tuple{typeof(FinancialFFT.gridding_padded), DenseVector{Complex{T}}} where {T <: IEEEFloat}
# The sum at the strikes in plain numbers is a loop, which Mooncake would record one operation at a time.
Mooncake.@mooncake_overlay FinancialFFT.grid_sum(g::Vector{T}, h::T, k::Vector{T}) where {T <: IEEEFloat} = FinancialFFT.grid_sum_broadcast(g, h, k)

# The complex sqrt of Base bitcasts its argument, which Mooncake refuses to differentiate. The overlay is only seen by Mooncake.
# Any real type, not only IEEEFloat: Mooncake over ForwardDiff (the nested derivatives of FinancialCalibrator) meets a
# Complex{<:Dual} here (FinancialCalibrator.jl#41).
Mooncake.@mooncake_overlay FinancialFFT.sqrt_mod(z::Complex{<:Real}) = sqrt(sqrt(abs2(z))) * cis(angle(z) / 2)

# Mooncake ignores ChainRulesCore.@ignore_derivatives and the marks of ChainRules: the constants for differentiation of the
# package are zero-derivative primitives, which it runs on the values instead of tracing them. The list, and what is left
# out of it here, is in src/01_hooks/constants.jl (#166).
for f in setdiff(FinancialFFT.CONSTANTS, FinancialFFT.NOT_MOONCAKE)
    @eval Mooncake.@zero_derivative DefaultCtx Tuple{$(typeof(f)), Vararg}
end

# The smile series outside SerialMode through its ChainRules rule (#107), in place of Mooncake's derivative of the broadcast.
Mooncake.@from_rrule DefaultCtx Tuple{typeof(FinancialFFT.phased_cos_sum), DenseVector{T}, DenseVector{T}, DenseVector{T}, DenseVector{T}} where {T <: IEEEFloat}
# and the sums of CosMethod there, for one option (#155) and for a smile (#160)
Mooncake.@from_rrule DefaultCtx Tuple{typeof(FinancialFFT.cos_payoff_sum), Val{P}, DenseVector{T}, DenseVector{T}, T, T} where {P, T <: IEEEFloat}
Mooncake.@from_rrule DefaultCtx Tuple{typeof(FinancialFFT.cos_smile_put), Val{P}, DenseVector{Complex{T}}, DenseVector{T}, T, DenseVector{T}, T} where {P, T <: IEEEFloat}
# The exponent of a grid through its ChainRules rule (D-039): the value and the derivatives of each node, instead of Mooncake's derivative of the broadcast. One
# method for each number of constants: @from_rrule takes no Vararg.
const Formula = Union{map(typeof, FinancialFFT.EXPONENT_FORMULAS)...}
for n = 2:11 # T and the constants: one to five, and the weights and variances of a mixture of up to five laws
    @eval Mooncake.@from_rrule DefaultCtx Tuple{typeof(FinancialFFT.exponent_values), Formula, DenseVector{Complex{T}}, $(fill(:T, n)...)} where {T <: IEEEFloat}
end
# A surface in one batch on the device (#92), through its ChainRules rule: one method for each number of constants, as above without T.
for n = 1:10
    @eval Mooncake.@from_rrule DefaultCtx Tuple{typeof(FinancialFFT.surface_prices), FinancialFFT.SurfaceSeries, Formula, Vector{Int}, Vector{Int}, Vector{Tuple{T, T}}, DenseVector{Bool}, DenseVector{T}, Vector{T}, Vector{T}, Vector{T}, Vector{T}, Vector{T}, Vector{T}, $(fill(:T, n)...)} where {T <: IEEEFloat}
end
# The pricers pass their arguments of the exponent as a broadcast not evaluated yet, which has no rule: an array for the differentiated code.
# materialize and not copy: on the device Mooncake has a rule for the first only (Mooncake 0.5.81, from Julia 1.11).
Mooncake.@mooncake_overlay FinancialFFT.exponent_values(f::Formula, imv::Base.Broadcast.Broadcasted, numbers::Vararg{IEEEFloat, N}) where {N} = FinancialFFT.exponent_values(f, Base.materialize(imv), numbers...)
# The Clenshaw sums of the CPU (COS and Lewis smiles, the CosDensityMethod density) in reverse mode (#111): derived by
# Mooncake, the recurrence pushed every term of every strike on its stacks; these rules run the O(N) pullback of the
# ChainRules rule, adding into the tangents of the coefficients (through @from_rrule, an array of N per strike).
# Vector only: the GPU does not run them. Forward mode keeps Mooncake's derivative of the loops.
Mooncake.@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialFFT.clenshaw_exp_sum), Vector{T}, Vector{T}, T, Val{V}} where {T <: IEEEFloat, V}
function Mooncake.rrule!!(::CoDual{typeof(FinancialFFT.clenshaw_exp_sum)}, c_re::CoDual{Vector{T}}, c_im::CoDual{Vector{T}}, θ::CoDual{T}, only::CoDual{Val{V}}) where {T <: IEEEFloat, V}
    y = FinancialFFT.clenshaw_exp_sum(primal(c_re), primal(c_im), primal(θ), primal(only))
    function clenshaw_exp_sum_pullback!!(ȳ)
        ā, b̄ = V ? (ȳ, zero(T)) : ȳ
        θ̄ = FinancialFFT.clenshaw_exp_sum_pullback!(tangent(c_re), tangent(c_im), primal(c_re), primal(c_im), primal(θ), ā, b̄, Val(true))
        return NoRData(), NoRData(), NoRData(), θ̄, NoRData()
    end
    return zero_fcodual(y), clenshaw_exp_sum_pullback!!
end
# The sums of a whole smile, strikes four at a time (#118): the same kernel per strike, adding into the tangents.
Mooncake.@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialFFT.clenshaw_exp_sums), Vector{T}, Vector{T}, Vector{T}, P} where {T <: IEEEFloat, P <: Union{Nothing, Vector{T}}}
function Mooncake.rrule!!(::CoDual{typeof(FinancialFFT.clenshaw_exp_sums)}, c_re::CoDual{Vector{T}}, c_im::CoDual{Vector{T}}, θ::CoDual{Vector{T}}, φ::CoDual{P}) where {T <: IEEEFloat, P <: Union{Nothing, Vector{T}}}
    S_re, S_im = FinancialFFT.clenshaw_exp_sums_parts(primal(c_re), primal(c_im), primal(θ))
    y = FinancialFFT.clenshaw_rotate(S_re, S_im, primal(φ))
    ȳ = zero(y)
    φ̄ = P === Nothing ? nothing : tangent(φ)
    function clenshaw_exp_sums_pullback!!(::NoRData)
        FinancialFFT.clenshaw_exp_sums_pullback!(tangent(c_re), tangent(c_im), tangent(θ), φ̄, primal(c_re), primal(c_im), primal(θ), primal(φ), S_re, S_im, ȳ)
        return NoRData(), NoRData(), NoRData(), NoRData(), NoRData()
    end
    return CoDual(y, ȳ), clenshaw_exp_sums_pullback!!
end
# The real series at many points (CosDensity, #123): the per-point kernel, adding into the tangents.
Mooncake.@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialFFT.clenshaw_cos_sums), Vector{T}, Vector{T}} where {T <: IEEEFloat}
function Mooncake.rrule!!(::CoDual{typeof(FinancialFFT.clenshaw_cos_sums)}, c::CoDual{Vector{T}}, θ::CoDual{Vector{T}}) where {T <: IEEEFloat}
    y = FinancialFFT.clenshaw_cos_sums(primal(c), primal(θ))
    ȳ = zero(y)
    function clenshaw_cos_sums_pullback!!(::NoRData)
        FinancialFFT.clenshaw_cos_sums_pullback!(tangent(c), tangent(θ), primal(c), primal(θ), ȳ)
        return NoRData(), NoRData(), NoRData()
    end
    return CoDual(y, ȳ), clenshaw_cos_sums_pullback!!
end
Mooncake.@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialFFT.clenshaw_cos_sum), Vector{T}, T} where {T <: IEEEFloat}
function Mooncake.rrule!!(::CoDual{typeof(FinancialFFT.clenshaw_cos_sum)}, coefficients::CoDual{Vector{T}}, θ::CoDual{T}) where {T <: IEEEFloat}
    y = FinancialFFT.clenshaw_cos_sum(primal(coefficients), primal(θ))
    function clenshaw_cos_sum_pullback!!(ȳ)
        θ̄ = FinancialFFT.clenshaw_cos_sum_pullback!(tangent(coefficients), primal(coefficients), primal(θ), ȳ, Val(true))
        return NoRData(), NoRData(), θ̄
    end
    return zero_fcodual(y), clenshaw_cos_sum_pullback!!
end

end
