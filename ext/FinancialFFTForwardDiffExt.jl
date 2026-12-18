module FinancialFFTForwardDiffExt

using FinancialFFT, ForwardDiff, FFTW
using MuladdMacro: @muladd
import FFTW: fft!, fft
import FinancialFFT: v_value_mod, brfft_mod

# Nested duals (Hessians): the value is the one of the innermost dual.
function v_value_mod(s::ForwardDiff.Dual)
    return v_value_mod(s.value)
end

dual_component(x, k) = k == 0 ? ForwardDiff.value(x) : ForwardDiff.partials(x, k)
# Index of the component along a new last dimension.
component_indices(::AbstractVector, N) = (0:N)'
component_indices(x::AbstractArray, N) = reshape(0:N, ntuple(_ -> 1, ndims(x))..., N + 1)

# The fft is linear, so it maps the values and each partial separately: they are stacked along a new last dimension,
# transformed by a single batched fft. Everything else is a broadcast, so that x can also be a GPU array. The components
# of nested duals (Hessians) are duals: their array goes through this method again, one dimension more per level.
function fft!(x::AbstractArray{Complex{ForwardDiff.Dual{Tg, T, N}}}, region = 1:ndims(x)) where {Tg, T <: Real, N}
    components = component_indices(x, N)
    M = @. complex(dual_component(real(x), components), dual_component(imag(x), components))
    FinancialFFT.fft_mod!(M, region)
    to_dual(value, partials...) = complex(ForwardDiff.Dual{Tg}(real(value), real.(partials)), ForwardDiff.Dual{Tg}(imag(value), imag.(partials)))
    x .= to_dual.(ntuple(k -> selectdim(M, ndims(M), k), Val(N + 1))...)
    return x
end

function fft(x::AbstractArray{Complex{ForwardDiff.Dual{Tg, T, N}}}, region = 1:ndims(x)) where {Tg, T <: Real, N}
    return fft!(copy(x), region)
end

# brfft is linear too: the components are stacked along a new last dimension and transformed by one batched brfft
# along the first; its output is real. Nested duals recurse as in fft!.
function brfft_mod(x::AbstractArray{Complex{ForwardDiff.Dual{Tg, T, N}}}, n::Integer, region = 1) where {Tg, T <: Real, N}
    components = component_indices(x, N)
    M = @. complex(dual_component(real(x), components), dual_component(imag(x), components))
    Y = brfft_mod(M, n, region)
    to_dual(value, partials...) = ForwardDiff.Dual{Tg}(value, partials)
    return to_dual.(ntuple(k -> selectdim(Y, ndims(Y), k), Val(N + 1))...)
end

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

end
