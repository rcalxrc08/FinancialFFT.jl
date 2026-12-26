# Sum over the first dimension: a number for a vector, one value per strike (column) for a matrix.
column_sums(terms::AbstractVector) = sum(terms)
column_sums(terms::AbstractMatrix) = vec(sum(terms; dims = 1))
# The sums of f.(args...) along dims, as a vector. On the device floats are summed as they are computed, one kernel and no array of the terms;
# dual numbers from such an array, 1.1-2.9 times faster there with 7 partials. A pair of sums in one pass is a complex number: 1.1-6.5 times
# faster than a tuple on the device, whose reduction is the slow part (#160).
lazy_sums(f, dims, args...) = vec(sum(reducible_terms(f, args...); dims))
lazy_total(f, args...) = sum(reducible_terms(f, args...))
function reducible_terms(f, args...)
    terms = Broadcast.instantiate(Broadcast.broadcasted(f, args...))
    return is_reducible(terms, Broadcast.combine_eltypes(f, args)) ? terms : copy(terms)
end
is_reducible(_, T) = T <: Union{Base.IEEEFloat, Complex{<:Base.IEEEFloat}}
# Base cannot reduce a lazy broadcast along a dimension without an init
is_reducible(::Broadcast.Broadcasted{<:Broadcast.DefaultArrayStyle}, _) = false
# Σ_j coefficient_j cos(u_j x + phase_j) for each x (a number or a vector, one per strike), as one broadcast over terms and
# strikes: the series of COS and of Lewis smiles outside SerialMode, where the coefficients cannot be indexed (GPU).
# transpose(x) puts one strike per column (lazily; a number stays a number): the exponent does not depend on the strike.
phased_cos_sum(coefficient, phase, u, x) = sum(@. coefficient * cos(u * x + phase))
phased_cos_sum(coefficient, phase, u, x::AbstractVector) = lazy_sums(phased_cos, 1, coefficient, phase, u, transpose(x))
# @inline: a call inside a kernel on dual numbers makes it 2-4 times slower (#160)
@inline phased_cos(c, φ, u, x) = c * cos(@muladd(u * x + φ))
# Reverse rule of the smile series (#107, #160). Zygote differentiates the broadcast over terms × strikes with dual numbers of
# four partials, one per argument, and reduces them: 11-13 times the price of a GPU smile in Float32. With θ = u xᵀ + phase
# and the cotangent ȳ of the strikes, two passes over the terms give everything, each one reduction of two sums:
# - over the terms, with the price: x̄_k = -ȳ_k Σ_j u_j c_j sin θ_jk;
# - over the strikes: c̄_j = Σ_k cos θ_jk ȳ_k, phasē_j = -c_j Σ_k sin θ_jk ȳ_k.
# ū_j = -c_j Σ_k x_k sin θ_jk ȳ_k is a thunk with a pass of its own: the frequencies are constants in every caller. Matrix products
# in place of the broadcast (the strike enters x additively) were slower on the GPU, where the fused broadcast is cheaper than a
# 101 × 4001 gemv.
function ChainRulesCore.rrule(::typeof(phased_cos_sum), coefficient, phase, u, x::AbstractVector)
    y_and_slope = lazy_sums(phased_cos_and_slope, 1, coefficient, phase, u, transpose(x))
    function phased_cos_sum_back(ȳ_)
        ȳ = cotangent_like(x, ChainRulesCore.unthunk(ȳ_))
        sums = lazy_sums(phased_cos_and_sin, 2, phase, u, transpose(x), transpose(ȳ))
        ū = ChainRulesCore.@thunk(-coefficient .* lazy_sums(phased_sin_x, 2, phase, u, transpose(x), transpose(ȳ)))
        return ChainRulesCore.NoTangent(), FinancialFFT.real.(sums), (@. -coefficient * FinancialFFT.imag(sums)), ū, (@. FinancialFFT.imag(y_and_slope) * ȳ)
    end
    return FinancialFFT.real.(y_and_slope), phased_cos_sum_back
end
@inline function phased_cos_and_slope(c, φ, u, x)
    s, co = sincos_mod(@muladd(u * x + φ))
    return complex(c * co, -u * c * s)
end
@inline function phased_cos_and_sin(φ, u, x, ȳ)
    s, co = sincos_mod(@muladd(u * x + φ))
    return complex(co * ȳ, s * ȳ)
end
@inline phased_sin_x(φ, u, x, ȳ) = sin(@muladd(u * x + φ)) * x * ȳ
# A cotangent on the device of x: the reverse rule of sum gives a lazy vector (FillArrays, PatternVectors) that a device
# kernel cannot read.
cotangent_like(_, ȳ) = ȳ
cotangent_like(x::AbstractVector, ȳ::AbstractVector) = typeof(ȳ) <: typeof(similar(x, eltype(ȳ))) ? ȳ : copyto!(similar(x, eltype(ȳ)), collect(ȳ))
