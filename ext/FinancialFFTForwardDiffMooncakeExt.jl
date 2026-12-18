module FinancialFFTForwardDiffMooncakeExt

using FinancialFFT, FinancialMonteCarlo, ForwardDiff, Mooncake
using Mooncake: CoDual, NoRData, DefaultCtx, ReverseMode, primal, tangent
using Base: IEEEFloat

# The vectorised exponents of Heston and VG in reverse mode (#125, D-022): one broadcast of the scalar kernel on
# ForwardDiff duals, one partial per field, T and the node (FinancialFFT.exponent_dual_forward, from the ForwardDiff
# extension), and a reduction for the pullback. An extension of both packages: without ForwardDiff, Mooncake derives
# its own rule of the broadcast, as before. A lazy argument is materialized first (the
# overlay is seen by Mooncake only), so that the primitive sees an array.
const DualRuleModel{T} = Union{FinancialMonteCarlo.HestonProcess{T, T, T, T, T, T, T}, FinancialMonteCarlo.VarianceGammaProcess{T, T, T, T}}
Mooncake.@mooncake_overlay FinancialFFT.characteristic_exponent_vi(imv::Base.Broadcast.Broadcasted, model::FinancialMonteCarlo.HestonProcess, T) = FinancialFFT.characteristic_exponent_vi(Base.materialize(imv), model, T)
Mooncake.@mooncake_overlay FinancialFFT.characteristic_exponent_vi(imv::Base.Broadcast.Broadcasted, model::FinancialMonteCarlo.VarianceGammaProcess, T) = FinancialFFT.characteristic_exponent_vi(Base.materialize(imv), model, T)
Mooncake.@is_primitive DefaultCtx ReverseMode Tuple{typeof(FinancialFFT.characteristic_exponent_vi), Vector{V}, M, T} where {T <: IEEEFloat, V <: Union{T, Complex{T}}, M <: DualRuleModel{T}}
function Mooncake.rrule!!(::CoDual{typeof(FinancialFFT.characteristic_exponent_vi)}, v::CoDual{Vector{V}}, model::CoDual{M}, T::CoDual{FT}) where {FT <: IEEEFloat, V <: Union{FT, Complex{FT}}, M <: DualRuleModel{FT}}
    y, Dψ = FinancialFFT.exponent_dual_forward(primal(v), primal(model), primal(T))
    ȳ = zero(y)
    v̄ = tangent(v)
    function characteristic_exponent_vi_pullback!!(::NoRData)
        p̄, T̄ = FinancialFFT.exponent_dual_pullback(Dψ, ȳ)
        if V <: Complex
            v̄ .+= FinancialFFT.exponent_node_cotangent.(Dψ, ȳ)
        else
            v̄ .+= real.(FinancialFFT.exponent_node_cotangent.(Dψ, ȳ))
        end
        return NoRData(), NoRData(), Mooncake.RData(NamedTuple{fieldnames(M)}(p̄)), T̄
    end
    return CoDual(y, ȳ), characteristic_exponent_vi_pullback!!
end

end
