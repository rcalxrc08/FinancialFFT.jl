module FinancialFFTHyperDualNumbersExt

using FinancialFFT, HyperDualNumbers, FFTW
import FFTW: fft!, fft
import FinancialFFT: v_value_mod, brfft_mod

function fft!(x::AbstractArray{T}) where {T <: Hyper{cpx}} where {cpx <: Complex{num}} where {num <: Number}
    Xcomplex, Xder1, Xder2, Xder12 = HyperDualNumbers.value.(x), HyperDualNumbers.epsilon1.(x), HyperDualNumbers.epsilon2.(x), HyperDualNumbers.epsilon12.(x)
    planned_fft = FinancialFFT.plan_fft_mod!(similar(Xcomplex))
    Xcomplex .= planned_fft * Xcomplex
    Xder1 .= planned_fft * Xder1
    Xder2 .= planned_fft * Xder2
    Xder12 .= planned_fft * Xder12
    @. x = hyper(Xcomplex, Xder1, Xder2, Xder12)
    nothing
end

function fft(x::AbstractArray{T}) where {T <: Hyper{cpx}} where {cpx <: Complex{num}} where {num <: Number}
    y = copy(x)
    fft!(y)
    return y
end

# brfft is linear: one transform per component, with one plan, whose output is real.
function brfft_mod(x::AbstractVector{T}, n::Integer) where {T <: Hyper{<:Complex}}
    value = HyperDualNumbers.value.(x)
    plan = plan_brfft(value, n)
    return hyper.(plan * value, plan * HyperDualNumbers.epsilon1.(x), plan * HyperDualNumbers.epsilon2.(x), plan * HyperDualNumbers.epsilon12.(x))
end

function v_value_mod(s::Hyper)
    return s.value
end

end
