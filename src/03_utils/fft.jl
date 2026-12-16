# FFTW transforms Float32 and Float64 only: the transforms of other floating-point types (BigFloat, Float16, DoubleFloats)
# are FFTA's, through the same AbstractFFTs functions and plans (fft, brfft, rfft, plan_brfft, …), on any length.

# The unnormalised inverse DFT y_j = Σ_k h_k exp(2πi jk / n) of the Hermitian vector h (h_{n-k} = conj(h_k)) given by
# its first n/2 + 1 entries x, which is real: brfft, which ignores the imaginary parts of x_0 and x_{n/2}. A function of
# its own, for the methods of the extensions of the AD back-ends (the CUDA one through brfft of CUFFT) and the rrule.
brfft_mod(x, n, region = 1) = brfft(x, n, region)

# An in-place FFT: FFTW's plan_fft! (CUFFT's on the device). FFTA has no in-place plans: for other floats its
# out-of-place plan, whose transform is copied into the argument. The AD element types keep the fft! of the extensions.
struct InPlaceFFTPlan{P}
    plan::P
end
Base.:*(p::InPlaceFFTPlan, x::AbstractArray) = copyto!(x, p.plan * x)
plan_fft_mod!(x::AbstractArray{<:Union{ComplexF32, ComplexF64}}, region...) = plan_fft!(x, region...)
plan_fft_mod!(x::AbstractArray{<:Complex{<:AbstractFloat}}, region...) = InPlaceFFTPlan(plan_fft(x, region...))
fft_mod!(x, region...) = fft!(x, region...)
fft_mod!(x::AbstractArray{<:Complex{<:AbstractFloat}}, region...) = plan_fft_mod!(x, region...) * x

# y = plan * x, written in y: FFTW's mul!; FFTA has no mul! for its real transforms, hence the copy of the product.
mul_mod!(y, plan, x) = copyto!(y, plan * x)
mul_mod!(y, plan::FFTW.FFTWPlan, x) = FFTW.mul!(y, plan, x)

# The adjoint of brfft_mod(·, n), for the derivatives ∂L/∂Re x + i ∂L/∂Im x of a real cotangent ȳ: the entries
# 1, …, n/2 - 1 of x stand for two entries of h, hence the weight 2; x_0 and x_{n/2} get the real values of rfft there,
# since their imaginary parts are ignored (an odd n has no x_{n/2}: the last weight is 2). The weights are a PatternVector,
# broadcast with the transform on the device too. A plan of rfft can be passed, to be reused.
function brfft_adjoint(ȳ, n, plan = plan_rfft(ȳ))
    r = plan * ȳ
    weights = ChainRulesCore.@ignore_derivatives iseven(n) ? PatternVector(length(r), PaddedFillPattern(Int8(1), Int8(2), Int8(1))) : PatternVector(length(r), InitialValuePattern(Int8(1), Int8(2)))
    return weights .* r
end
# Zygote (the rule of AbstractFFTs builds its weights on the CPU, which fails on the device).
function ChainRulesCore.rrule(::typeof(brfft_mod), x::AbstractVector, n::Integer)
    project_x = ChainRulesCore.ProjectTo(x)
    brfft_mod_pullback(ȳ) = ChainRulesCore.NoTangent(), project_x(brfft_adjoint(real(ChainRulesCore.unthunk(ȳ)), n)), ChainRulesCore.NoTangent()
    return brfft_mod(x, n), brfft_mod_pullback
end
