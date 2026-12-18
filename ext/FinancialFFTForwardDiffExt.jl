module FinancialFFTForwardDiffExt

using FinancialFFT, ForwardDiff, FFTW, FinancialMonteCarlo, ChainRulesCore
using MuladdMacro: @muladd
import FFTW: fft!, fft
import FinancialFFT: v_value_mod, brfft_mod
using Base: IEEEFloat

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

# Mixed-mode reverse rules of the vectorised exponents (#125): the scalar kernel is broadcast once on dual
# numbers with one partial per field of the model, one for T and one for the node (the exponent is holomorphic in it,
# so the partial along the real axis is ψ'); the pullback reduces them, p̄_k = Σ_j real(conj(ȳ_j) ∂_k ψ_j), and
# v̄_j = conj(ψ'_j) ȳ_j. Nothing is taped per node but the duals themselves: N + 1 = P + 3 numbers per complex part.
struct ExponentTag end
@inline function exponent_seed(::Type{D}, x, ::Val{k}) where {D <: ForwardDiff.Dual, k}
    FT = ForwardDiff.valtype(D)
    N = ForwardDiff.npartials(D)
    return D(x, ForwardDiff.Partials(ntuple(j -> FT(j == k), Val(N))))
end
@inline function exponent_node_seed(::Type{D}, z) where {D <: ForwardDiff.Dual}
    N = ForwardDiff.npartials(D)
    return complex(exponent_seed(D, real(z), Val(N)), D(imag(z)))
end
@inline dual_value(d::Complex{<:ForwardDiff.Dual}) = complex(ForwardDiff.value(real(d)), ForwardDiff.value(imag(d)))
# Σ_j real(conj(ȳ_j) ψ_j) as a dual: its partials are the cotangents of the parameters and T.
@inline @muladd exponent_contribution(d, ȳ) = real(ȳ) * real(d) + imag(ȳ) * imag(d)
@inline function FinancialFFT.exponent_node_cotangent(d::Complex{<:ForwardDiff.Dual{Tg, FT, N}}, ȳ) where {Tg, FT, N}
    return conj(complex(ForwardDiff.partials(real(d), N), ForwardDiff.partials(imag(d), N))) * ȳ
end
function FinancialFFT.exponent_dual_forward(imv::AbstractArray, model::M, T::FT) where {M, FT <: IEEEFloat}
    params = FinancialFFT.model_parameters(model)
    P = length(params)
    D = ForwardDiff.Dual{ExponentTag, FT, P + 2}
    dparams = ntuple(k -> exponent_seed(D, FT(params[k]), Val(k)), Val(P))
    dT = exponent_seed(D, T, Val(P + 1))
    constants = FinancialFFT.exponent_constants(M, dparams...)
    Dψ = FinancialFFT.exponent_kernel(M).(exponent_node_seed.(D, imv), constants..., dT)
    return dual_value.(Dψ), Dψ
end
# The cotangents of the fields (a tuple) and of T.
function FinancialFFT.exponent_dual_pullback(Dψ::AbstractArray{<:Complex{<:ForwardDiff.Dual{Tg, FT, N}}}, ȳ) where {Tg, FT, N}
    total = sum(Broadcast.instantiate(Broadcast.broadcasted(exponent_contribution, Dψ, ȳ)))
    p̄ = ForwardDiff.partials(total).values
    return ntuple(k -> p̄[k], Val(N - 2)), p̄[N-1]
end
for M in (FinancialMonteCarlo.HestonProcess{FT, FT, FT, FT, FT, FT, FT} where {FT}, FinancialMonteCarlo.VarianceGammaProcess{FT, FT, FT, FT} where {FT})
    @eval function ChainRulesCore.rrule(::RuleConfig{>:HasReverseMode}, ::typeof(FinancialFFT.characteristic_exponent_vi), v::AbstractArray{<:Union{FT, Complex{FT}}}, model::$(M){FT}, T::FT) where {FT <: IEEEFloat}
        y, Dψ = FinancialFFT.exponent_dual_forward(v, model, T)
        project_v = ProjectTo(v)
        function characteristic_exponent_vi_dual_pullback(ȳ_)
            ȳ = unthunk(ȳ_)
            ȳ isa AbstractZero && return NoTangent(), ZeroTangent(), ZeroTangent(), ZeroTangent()
            p̄, T̄ = FinancialFFT.exponent_dual_pullback(Dψ, ȳ)
            v̄ = @thunk project_v(FinancialFFT.exponent_node_cotangent.(Dψ, ȳ))
            model̄ = Tangent{typeof(model)}(; NamedTuple{fieldnames(typeof(model))}(p̄)...)
            return NoTangent(), v̄, model̄, T̄
        end
        return y, characteristic_exponent_vi_dual_pullback
    end
end

end
