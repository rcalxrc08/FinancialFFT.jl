module FinancialFFTForwardDiffExt

using FinancialFFT, ForwardDiff, FFTW
using MuladdMacro: @muladd
import FinancialFFT: brfft_mod, transform_length, RealTransform

dual_component(x, k) = k == 0 ? ForwardDiff.value(x) : ForwardDiff.partials(x, k)
# Index of the component along a new last dimension.
component_indices(::AbstractVector, N) = (0:N)'
component_indices(x::AbstractArray, N) = reshape(0:N, ntuple(_ -> 1, ndims(x))..., N + 1)

# brfft is linear: the values and each partial are stacked along a new last dimension and transformed by one batched
# brfft along the first; its output is real. Everything else is a broadcast, so that x can also be a GPU array. The
# components of nested duals (Hessians) are duals: their array goes through this method again, one dimension more per level.
function brfft_mod(x::AbstractArray{Complex{ForwardDiff.Dual{Tg, T, N}}}, n::Integer, region = 1) where {Tg, T <: Real, N}
    components = component_indices(x, N)
    M = @. complex(dual_component(real(x), components), dual_component(imag(x), components))
    Y = brfft_mod(M, n, region)
    to_dual(value, partials...) = ForwardDiff.Dual{Tg}(value, partials)
    return to_dual.(ntuple(k -> selectdim(Y, ndims(Y), k), Val(N + 1))...)
end

# the plans kept by a pricing plan are those of one vector: the batch is planned here
brfft_mod(x::AbstractVector{Complex{ForwardDiff.Dual{Tg, T, N}}}, transform::RealTransform) where {Tg, T <: Real, N} = brfft_mod(x, transform_length(transform))

# The exponents (D-039), from the value and the derivatives that every back-end uses: evaluated once, on plain numbers, then a combination of complex numbers for
# each partial. For the duals of one tag and one length, as FinancialMonteCarlo promotes the parameters, with plain numbers among them; where duals of
# two levels meet, the formula itself.
dual_value(x) = x
dual_value(x::ForwardDiff.Dual) = ForwardDiff.value(x)
dual_value(x::Complex{<:ForwardDiff.Dual}) = complex(ForwardDiff.value(real(x)), ForwardDiff.value(imag(x)))
@inline add_partial(s, ∂, x, k) = s
@inline add_partial(s, ∂, x::ForwardDiff.Dual, k) = @muladd ∂ * ForwardDiff.partials(x, k) + s
@inline add_partial(s, ∂, x::Complex{<:ForwardDiff.Dual}, k) = @muladd ∂ * complex(ForwardDiff.partials(real(x), k), ForwardDiff.partials(imag(x), k)) + s
@inline add_partials(s, ::Tuple{}, ::Tuple{}, k) = s
@inline add_partials(s, ∂::Tuple, x::Tuple, k) = add_partials(add_partial(s, first(∂), first(x), k), Base.tail(∂), Base.tail(x), k)
@inline function dual_exponent(::Type{ForwardDiff.Dual{Tg, V, N}}, partials, args) where {Tg, V, N}
    ψ, ∂ = first(partials), Base.tail(partials)
    dψ = ntuple(k -> add_partials(zero(ψ), ∂, args, k), Val(N))
    return complex(ForwardDiff.Dual{Tg}(real(ψ), map(real, dψ)), ForwardDiff.Dual{Tg}(imag(ψ), map(imag, dψ)))
end
@inline one_level(::Type{D}, args) where {D} = all(x -> !(real(typeof(x)) <: ForwardDiff.Dual) || real(typeof(x)) === D, args)
@inline function FinancialFFT.exponent_of_type(::Type{D}, f::F, imv::Complex, numbers::Vararg{Any, N}) where {F, N, D <: ForwardDiff.Dual}
    args = (imv, numbers...)
    one_level(D, args) || return f(args...)
    return dual_exponent(D, FinancialFFT.value_and_partials(f, map(dual_value, args)...), args)
end
@inline FinancialFFT.sincos_lane(x::ForwardDiff.Dual) = FinancialFFT.sincos_in_range(x)
@inline FinancialFFT.cos_lane(x::ForwardDiff.Dual) = last(FinancialFFT.sincos_lane(x))

# The sums of a CPU smile with dual coefficients and dual points (#128). S(c, θ) = Σ_k c_k exp(i k θ) has
# ∂S/∂θ = S(i k c, θ), so the partials of θ become one more partial of the coefficients, the sum runs at the plain
# values of θ, and ∂_j S = (∂_j S)|θ fixed + ∂_j θ ∂S/∂θ. A recurrence with dual t = 2 cos θ costs about twice one with a
# plain t, and compiles badly for some widths (3 and 4 partials 1.9-3.9x slower on Julia 1.13 than on 1.12, JuliaLang/julia#65855); the
# recurrence with a plain t is fast at every width, on both.
function FinancialFFT.clenshaw_exp_sums_parts(c_re::Vector{D}, c_im::Vector{D}, θ::Vector{D}) where {Tg, T <: Base.IEEEFloat, N, D <: ForwardDiff.Dual{Tg, T, N}}
    k0 = firstindex(c_re)
    # the coefficients of ∂S/∂θ: i k (c_re + i c_im) = -k c_im + i k c_re, as partial N + 1
    with_θ(c, extra) = ForwardDiff.Dual{Tg}(ForwardDiff.value(c), (ForwardDiff.partials(c).values..., extra))
    e_re = [with_θ(c_re[k], -(k - k0) * ForwardDiff.value(c_im[k])) for k in eachindex(c_re)]
    e_im = [with_θ(c_im[k], (k - k0) * ForwardDiff.value(c_re[k])) for k in eachindex(c_im)]
    S = map(t -> FinancialFFT.clenshaw_exp_sum(e_re, e_im, ForwardDiff.value(t)), θ)
    chain(s, t) = ForwardDiff.Dual{Tg}(ForwardDiff.value(s), ntuple(j -> @muladd(ForwardDiff.partials(t, j) * ForwardDiff.partials(s, N + 1) + ForwardDiff.partials(s, j)), Val(N)))
    return chain.(first.(S), θ), chain.(last.(S), θ)
end
# Dual points only: the derivatives in the spot or the strikes of a COS smile, whose coefficients do not depend on them
# (#155). S and ∂S/∂θ are two plain smiles, four strikes at a time.
function FinancialFFT.clenshaw_exp_sums_parts(c_re::Vector{T}, c_im::Vector{T}, θ::Vector{D}) where {Tg, T <: Base.IEEEFloat, N, D <: ForwardDiff.Dual{Tg, T, N}}
    k = eachindex(c_re) .- firstindex(c_re)
    θ_v = ForwardDiff.value.(θ)
    S_re, S_im = FinancialFFT.clenshaw_exp_sums_parts(c_re, c_im, θ_v)
    dS_re, dS_im = FinancialFFT.clenshaw_exp_sums_parts((@. -k * c_im), (@. k * c_re), θ_v)
    chain(s, ds, t) = ForwardDiff.Dual{Tg}(s, ds * ForwardDiff.partials(t))
    return chain.(S_re, dS_re, θ), chain.(S_im, dS_im, θ)
end

end
