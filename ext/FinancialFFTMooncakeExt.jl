module FinancialFFTMooncakeExt

using FinancialFFT, Mooncake, FFTW
using Mooncake: CoDual, Dual, NoRData, DefaultCtx, ForwardMode, ReverseMode, primal, tangent
using Base: IEEEFloat

# Mooncake cannot differentiate through the FFTW plan (a foreigncall), so fft is a primitive.
# fft is linear, so the tangent is the fft of the tangent and the adjoint is the unnormalized inverse transform.
# DenseVector: CPU arrays and CuArrays alike (#63), whose plans come from cuFFT through the same AbstractFFTs calls;
# without the rule Mooncake tries to differentiate cuFFT's plan creation, a try/catch it does not support.
const ComplexVector = DenseVector{<:Complex{<:IEEEFloat}}

Mooncake.@is_primitive DefaultCtx ForwardMode Tuple{typeof(fft), ComplexVector}
function Mooncake.frule!!(::Dual{typeof(fft)}, x::Dual{<:ComplexVector})
    # one plan for the two transforms
    plan = plan_fft(primal(x))
    return Dual(plan * primal(x), plan * tangent(x))
end

Mooncake.@is_primitive DefaultCtx ReverseMode Tuple{typeof(fft), ComplexVector}
function Mooncake.rrule!!(::CoDual{typeof(fft)}, x::CoDual{<:ComplexVector})
    y = fft(primal(x))
    dy = zero(y)
    dx = tangent(x)
    function fft_pullback!!(::NoRData)
        dx .+= bfft(dy)
        return NoRData(), NoRData()
    end
    return CoDual(y, dy), fft_pullback!!
end

# brfft_mod as well: the tangent is brfft of the tangent, the adjoint brfft_adjoint (the output is real).
Mooncake.@is_primitive DefaultCtx ForwardMode Tuple{typeof(FinancialFFT.brfft_mod), ComplexVector, Int}
function Mooncake.frule!!(::Dual{typeof(FinancialFFT.brfft_mod)}, x::Dual{<:ComplexVector}, n::Dual{Int})
    plan = plan_brfft(primal(x), primal(n))
    return Dual(plan * primal(x), plan * tangent(x))
end

Mooncake.@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialFFT.brfft_mod), ComplexVector, Int}
function Mooncake.rrule!!(::CoDual{typeof(FinancialFFT.brfft_mod)}, x::CoDual{<:ComplexVector}, n::CoDual{Int})
    y = brfft(primal(x), primal(n))
    dy = zero(y)
    dx = tangent(x)
    function brfft_pullback!!(::NoRData)
        dx .+= FinancialFFT.brfft_adjoint(dy, primal(n))
        return NoRData(), NoRData(), NoRData()
    end
    return CoDual(y, dy), brfft_pullback!!
end

# The complex sqrt of Base bitcasts its argument, which Mooncake refuses to differentiate. The overlay is only seen by Mooncake.
# Any real type, not only IEEEFloat: Mooncake over ForwardDiff (the nested derivatives of FinancialCalibrator) meets a
# Complex{<:Dual} here (FinancialCalibrator.jl#41).
Mooncake.@mooncake_overlay FinancialFFT.sqrt_mod(z::Complex{<:Real}) = sqrt(sqrt(abs2(z))) * cis(angle(z) / 2)

# Mooncake ignores ChainRulesCore.@ignore_derivatives: the quantities that must stay constants go through this hook.
Mooncake.@zero_derivative DefaultCtx Tuple{typeof(FinancialFFT.ignore_derivatives_mod), IEEEFloat}
# On an array too: its broadcast of the scalar method is differentiated as the identity on the GPU (#106: the strike
# offsets of the CosDensityMethod price and the integration grids lost their derivative in S0).
Mooncake.@zero_derivative DefaultCtx Tuple{typeof(FinancialFFT.ignore_derivatives_mod), AbstractArray{<:IEEEFloat}}
# The strike sums of the CosDensityMethod price, a constant (#106).
Mooncake.@zero_derivative DefaultCtx Tuple{typeof(FinancialFFT.cos_density_strike_sums), Any, Any, Any, Any, Any, Any}
# The optimum of a tail of the Chernoff range and the constants of CosMethod (N, the optima and the tail of its range):
# primitives, so that Mooncake runs the search on the values instead of differentiating it and dropping the result (#64).
Mooncake.@zero_derivative DefaultCtx Tuple{typeof(FinancialFFT.chernoff_optimum_constant), Any, Any, Any, Any, Any, Any}
Mooncake.@zero_derivative DefaultCtx Tuple{typeof(FinancialFFT.cos_bound_and_terms), Any, Any, Any, Any, Any}
Mooncake.@zero_derivative DefaultCtx Tuple{typeof(FinancialFFT.log_moneyness_value), Any, Any}
# The stencils of the interpolations (Carr-Madan, FFTDensityInverter): integer index arrays from the values. As
# primitives Mooncake runs them on the values; otherwise it broadcasts them over its dual numbers, which on the GPU
# fails in floor(Int, ·) (#63).
Mooncake.@zero_derivative DefaultCtx Tuple{typeof(FinancialFFT.lagrange_stencils), AbstractArray, Integer}
Mooncake.@zero_derivative DefaultCtx Tuple{typeof(FinancialFFT.density_stencils), AbstractArray, Integer}

# The smile series outside SerialMode through its ChainRules rule (#107), in place of Mooncake's derivative of the broadcast.
Mooncake.@from_rrule DefaultCtx Tuple{typeof(FinancialFFT.phased_cos_sum), DenseVector{T}, DenseVector{T}, DenseVector{T}, DenseVector{T}} where {T <: IEEEFloat}

end
