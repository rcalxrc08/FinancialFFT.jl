module FinancialFFTMooncakeExt

using FinancialFFT, Mooncake, FFTW, FinancialMonteCarlo
using Mooncake: CoDual, Dual, NoRData, DefaultCtx, ForwardMode, ReverseMode, primal, tangent, zero_fcodual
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

# The vectorised exponents of Heston and VG in reverse mode (#125, prototype): the forward pass is the plain exponent; the pullback
# a fused reduction of the kernel on ForwardDiff duals (FinancialFFT.exponent_param_cotangents, defined by the ForwardDiff
# extension, which must be loaded) and an in-place fused broadcast for the nodes: nothing is kept between the passes. A lazy argument is materialized first (the
# overlay is seen by Mooncake only), so that the primitive sees an array.
const DualRuleModel{T} = Union{FinancialMonteCarlo.HestonProcess{T, T, T, T, T, T, T}, FinancialMonteCarlo.VarianceGammaProcess{T, T, T, T}}
Mooncake.@mooncake_overlay FinancialFFT.characteristic_exponent_vi(imv::Base.Broadcast.Broadcasted, model::FinancialMonteCarlo.HestonProcess, T) = FinancialFFT.characteristic_exponent_vi(Base.materialize(imv), model, T)
Mooncake.@mooncake_overlay FinancialFFT.characteristic_exponent_vi(imv::Base.Broadcast.Broadcasted, model::FinancialMonteCarlo.VarianceGammaProcess, T) = FinancialFFT.characteristic_exponent_vi(Base.materialize(imv), model, T)
Mooncake.@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialFFT.characteristic_exponent_vi), Vector{V}, M, T} where {T <: IEEEFloat, V <: Union{T, Complex{T}}, M <: DualRuleModel{T}}
function Mooncake.rrule!!(::CoDual{typeof(FinancialFFT.characteristic_exponent_vi)}, v::CoDual{Vector{V}}, model::CoDual{M}, T::CoDual{FT}) where {FT <: IEEEFloat, V <: Union{FT, Complex{FT}}, M <: DualRuleModel{FT}}
    vp, mp, Tp = primal(v), primal(model), primal(T)
    y = FinancialFFT.characteristic_exponent_vi(vp, mp, Tp)
    ȳ = zero(y)
    v̄ = tangent(v)
    function characteristic_exponent_vi_pullback!!(::NoRData)
        p̄, T̄ = FinancialFFT.exponent_param_cotangents(vp, mp, Tp, ȳ)
        # in place, fused: no array of the node cotangents
        if V <: Complex
            v̄ .+= FinancialFFT.exponent_node_cotangents(vp, mp, Tp, ȳ)
        else
            v̄ .+= real.(FinancialFFT.exponent_node_cotangents(vp, mp, Tp, ȳ))
        end
        return NoRData(), NoRData(), Mooncake.RData(NamedTuple{fieldnames(M)}(p̄)), T̄
    end
    return CoDual(y, ȳ), characteristic_exponent_vi_pullback!!
end

end
