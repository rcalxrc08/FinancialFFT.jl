# FFTW transforms Float32 and Float64 only: the transforms of other floating-point types (BigFloat, Float16, DoubleFloats)
# are FFTA's, through the same AbstractFFTs functions and plans (brfft, rfft, plan_brfft, …), on any length.

# The unnormalised inverse DFT y_j = Σ_k h_k exp(2πi jk / n) of the Hermitian vector h (h_{n-k} = conj(h_k)) given by
# its first n/2 + 1 entries x, which is real: brfft, which ignores the imaginary parts of x_0 and x_{n/2}. A function of
# its own, for the methods of the extensions of the AD back-ends (the CUDA one through brfft of CUFFT) and the rrule.
# region: the dimension transformed, for the batch of ForwardDiff.
brfft_mod(x, n::Integer, region) = brfft(x, n, region)
# The second argument of brfft_mod: the length n of the transform, or a RealTransform, n with FFTW's plans of it and of its
# adjoint, kept by a pricing plan (#94): planning costs 25-50 μs per transform, as much as a transform of 2^13. A constant
# for every back-end (FinancialMonteCarlo's extensions). The plans are used where they apply, on a vector of their number
# type: the batched transform of ForwardDiff, and other types, are planned as with n.
struct RealTransform{backwardType, forwardType} <: FinancialMonteCarlo.AbstractPlanStructure
    n::Int
    backward::backwardType # brfft
    forward::forwardType # rfft, for the adjoint
end
const TransformLength = Union{Integer, RealTransform}
transform_length(n::Integer) = n
transform_length(transform::RealTransform) = transform.n
ChainRulesCore.@non_differentiable transform_length(::Any)
brfft_plan(x, transform::TransformLength) = plan_brfft(x, transform_length(transform))
brfft_plan(::Vector{Complex{T}}, transform::RealTransform{<:FFTW.FFTWPlan{Complex{T}}}) where {T} = transform.backward
rfft_plan(y, ::TransformLength) = plan_rfft(y)
rfft_plan(::Vector{T}, transform::RealTransform{<:Any, <:FFTW.FFTWPlan{T}}) where {T} = transform.forward
brfft_mod(x, transform::TransformLength) = brfft_plan(x, transform) * x
# The transform of length n for a plan with numbers of type FT: FFTW's plans on the CPU. CUDA keeps its own plans, and
# FFTA plans the other float types in less time than it transforms them: the length alone.
real_transform(::Type{FT}, n, ::FinancialMonteCarlo.AbstractMode) where {FT} = n
real_transform(::Type{FT}, n, ::FinancialMonteCarlo.SerialMode) where {FT <: Union{Float32, Float64}} = RealTransform(n, plan_brfft(zeros(Complex{FT}, n ÷ 2 + 1), n), plan_rfft(zeros(FT, n)))

# y = plan * x, written in y: FFTW's mul!; FFTA has no mul! for its real transforms, hence the copy of the product.
mul_mod!(y, plan, x) = copyto!(y, plan * x)
mul_mod!(y, plan::FFTW.FFTWPlan, x) = FFTW.mul!(y, plan, x)

# The weights of brfft_adjoint (below) on the len entries of an rfft of length n: constants for differentiation.
brfft_adjoint_weights(n, len) = iseven(n) ? PatternVector(len, PaddedFillPattern(Int8(1), Int8(2), Int8(1))) : PatternVector(len, InitialValuePattern(Int8(1), Int8(2)))
ChainRulesCore.@non_differentiable brfft_adjoint_weights(::Any, ::Any)
# The adjoint of brfft_mod(·, n), for the derivatives ∂L/∂Re x + i ∂L/∂Im x of a real cotangent ȳ: the entries
# 1, …, n/2 - 1 of x stand for two entries of h, hence the weight 2; x_0 and x_{n/2} get the real values of rfft there,
# since their imaginary parts are ignored (an odd n has no x_{n/2}: the last weight is 2). The weights are a PatternVector,
# broadcast with the transform on the device too. A plan of rfft can be passed, to be reused.
function brfft_adjoint(ȳ, n, plan = plan_rfft(ȳ))
    r = plan * ȳ
    return brfft_adjoint_weights(n, length(r)) .* r
end
# Zygote (the rule of AbstractFFTs builds its weights on the CPU, which fails on the device).
function ChainRulesCore.rrule(::typeof(brfft_mod), x::AbstractVector, transform::TransformLength)
    project_x = ChainRulesCore.ProjectTo(x)
    n = transform_length(transform)
    function brfft_mod_pullback(ȳ_)
        ȳ = real(ChainRulesCore.unthunk(ȳ_))
        return ChainRulesCore.NoTangent(), project_x(brfft_adjoint(ȳ, n, rfft_plan(ȳ, transform))), ChainRulesCore.NoTangent()
    end
    return brfft_mod(x, transform), brfft_mod_pullback
end
