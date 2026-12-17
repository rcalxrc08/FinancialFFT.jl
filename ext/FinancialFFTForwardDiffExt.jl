module FinancialFFTForwardDiffExt

using FinancialFFT, ForwardDiff, FFTW, FinancialMonteCarlo, ChainRulesCore, MuladdMacro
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

# Mixed-mode reverse rules of the vectorised exponents (#125): the forward pass is the plain exponent; the pullback
# evaluates the scalar kernel again on dual numbers, one partial per field of the model and one for T, inside a lazy
# reduction p̄_k = Σ_j real(conj(ȳ_j) ∂_k ψ_j): no array of duals is kept between the passes or built in the pullback.
# The cotangent of the nodes, v̄_j = conj(ψ'_j) ȳ_j (the exponent is holomorphic in the node, so ψ' is its derivative
# along the real axis), is a separate lazy broadcast on duals with one partial, materialized only where it is used.
struct ExponentTag end
@inline function exponent_seed(::Type{D}, x, ::Val{k}) where {D <: ForwardDiff.Dual, k}
    FT = ForwardDiff.valtype(D)
    N = ForwardDiff.npartials(D)
    return D(x, ForwardDiff.Partials(ntuple(j -> FT(j == k), Val(N))))
end
# Σ_j real(conj(ȳ_j) ψ_j) as a dual: its partials are the cotangents of the parameters and T.
@inline @muladd exponent_contribution(d, ȳ) = real(ȳ) * real(d) + imag(ȳ) * imag(d)
# The kernel at node z with the dual constants: an isbits callable, captured by the lazy broadcasts (CPU and GPU)
struct ExponentContribution{K, C, D}
    kernel::K
    constants::C
    dT::D
end
@inline (e::ExponentContribution)(z, ȳ) = exponent_contribution(e.kernel(z, e.constants..., e.dT), ȳ)
struct NodeCotangent{K, C, T}
    kernel::K
    constants::C
    T::T
end
@inline function (e::NodeCotangent)(z, ȳ)
    FT = typeof(e.T)
    D = ForwardDiff.Dual{ExponentTag, FT, 1}
    d = e.kernel(complex(D(real(z), ForwardDiff.Partials((one(FT),))), D(imag(z))), e.constants..., e.T)
    return conj(complex(ForwardDiff.partials(real(d), 1), ForwardDiff.partials(imag(d), 1))) * ȳ
end
# The cotangents of the fields (a tuple) and of T: one fused reduction over the nodes.
function FinancialFFT.exponent_param_cotangents(imv::AbstractArray, model::M, T::FT, ȳ) where {M, FT <: IEEEFloat}
    params = FinancialFFT.model_parameters(model)
    P = length(params)
    D = ForwardDiff.Dual{ExponentTag, FT, P + 1}
    dparams = ntuple(k -> exponent_seed(D, FT(params[k]), Val(k)), Val(P))
    dT = exponent_seed(D, T, Val(P + 1))
    term = ExponentContribution(FinancialFFT.exponent_kernel(M), FinancialFFT.exponent_constants(M, dparams...), dT)
    total = sum(Broadcast.instantiate(Broadcast.broadcasted(term, imv, ȳ)))
    p̄ = ForwardDiff.partials(total).values
    return ntuple(k -> p̄[k], Val(P)), p̄[P+1]
end
# The cotangent of the nodes, lazy (a Broadcasted): materialize it, or add it in place into a tangent.
function FinancialFFT.exponent_node_cotangents(imv::AbstractArray, model::M, T::FT, ȳ) where {M, FT <: IEEEFloat}
    constants = FinancialFFT.exponent_constants(M, map(FT, FinancialFFT.model_parameters(model))...)
    return Broadcast.broadcasted(NodeCotangent(FinancialFFT.exponent_kernel(M), constants, T), imv, ȳ)
end
for M in (FinancialMonteCarlo.HestonProcess{FT, FT, FT, FT, FT, FT, FT} where {FT}, FinancialMonteCarlo.VarianceGammaProcess{FT, FT, FT, FT} where {FT})
    @eval function ChainRulesCore.rrule(::RuleConfig{>:HasReverseMode}, ::typeof(FinancialFFT.characteristic_exponent_vi), v::AbstractArray{<:Union{FT, Complex{FT}}}, model::$(M){FT}, T::FT) where {FT <: IEEEFloat}
        y = FinancialFFT.characteristic_exponent_vi(v, model, T)
        project_v = ProjectTo(v)
        function characteristic_exponent_vi_dual_pullback(ȳ_)
            ȳ = unthunk(ȳ_)
            ȳ isa AbstractZero && return NoTangent(), ZeroTangent(), ZeroTangent(), ZeroTangent()
            p̄, T̄ = FinancialFFT.exponent_param_cotangents(v, model, T, ȳ)
            v̄ = @thunk project_v(Base.materialize(FinancialFFT.exponent_node_cotangents(v, model, T, ȳ)))
            model̄ = Tangent{typeof(model)}(; NamedTuple{fieldnames(typeof(model))}(p̄)...)
            return NoTangent(), v̄, model̄, T̄
        end
        return y, characteristic_exponent_vi_dual_pullback
    end
end

end
