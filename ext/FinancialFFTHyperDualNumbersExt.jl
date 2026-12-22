module FinancialFFTHyperDualNumbersExt

using FinancialFFT, HyperDualNumbers, FFTW
import FinancialFFT: brfft_mod, brfft_plan, TransformLength

# brfft is linear: one transform per component, with one plan, whose output is real.
function brfft_mod(x::AbstractVector{T}, transform::TransformLength) where {T <: Hyper{<:Complex}}
    value = HyperDualNumbers.value.(x)
    plan = brfft_plan(value, transform)
    return hyper.(plan * value, plan * HyperDualNumbers.epsilon1.(x), plan * HyperDualNumbers.epsilon2.(x), plan * HyperDualNumbers.epsilon12.(x))
end

end
