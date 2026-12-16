# Sum over the first dimension: a number for a vector, one value per strike (column) for a matrix.
column_sums(terms::AbstractVector) = sum(terms)
column_sums(terms::AbstractMatrix) = vec(sum(terms; dims = 1))
# Σ_j coefficient_j cos(u_j x + phase_j) for each x (a number or a vector, one per strike), as one broadcast over terms and
# strikes: the series of COS and of Lewis smiles outside SerialMode, where the coefficients cannot be indexed (GPU).
# transpose(x) puts one strike per column (lazily; a number stays a number): the exponent does not depend on the strike.
phased_cos_sum(coefficient, phase, u, x) = column_sums(@. coefficient * cos(u * $transpose(x) + phase))
# Reverse rule of the smile series (#107). Zygote differentiates the broadcast over terms × strikes with dual numbers of
# four partials, one per argument, and reduces them: 11-13 times the price of a GPU smile in Float32. With θ = u xᵀ + phase
# and the cotangent ȳ of the strikes, the derivatives are reductions of two fused broadcasts, one of cos θ and one of
# coefficient sin θ ȳ (the forward one is the price itself):
#   c̄_j = Σ_k cos θ_jk ȳ_k, phasē_j = -Σ_k c_j sin θ_jk ȳ_k, x̄_k = -Σ_j u_j c_j sin θ_jk ȳ_k, ū_j = -Σ_k x_k c_j sin θ_jk ȳ_k
# (ū as a thunk: the frequencies are constants in every caller). Matrix products in place of the broadcast (the strike
# enters x additively) were slower on the GPU, where the fused broadcast is cheaper than a 101 × 4001 gemv.
function ChainRulesCore.rrule(::typeof(phased_cos_sum), coefficient, phase, u, x::AbstractVector)
    y = phased_cos_sum(coefficient, phase, u, x)
    function phased_cos_sum_back(ȳ_)
        ȳ = transpose(cotangent_like(x, ChainRulesCore.unthunk(ȳ_)))
        θ = @muladd @. u * $transpose(x) + phase
        c̄ = vec(sum(@. cos(θ) * ȳ; dims = 2))
        S = @. coefficient * sin(θ) * ȳ
        phasē = -vec(sum(S; dims = 2))
        x̄ = -vec(sum(u .* S; dims = 1))
        ū = ChainRulesCore.@thunk(-vec(sum(S .* transpose(x); dims = 2)))
        return ChainRulesCore.NoTangent(), c̄, phasē, ū, x̄
    end
    return y, phased_cos_sum_back
end
# A cotangent on the device of x: the reverse rule of sum gives a lazy vector (FillArrays, PatternVectors) that a device
# kernel cannot read.
cotangent_like(_, ȳ) = ȳ
cotangent_like(x::AbstractVector, ȳ::AbstractVector) = typeof(ȳ) <: typeof(similar(x, eltype(ȳ))) ? ȳ : copyto!(similar(x, eltype(ȳ)), collect(ȳ))
