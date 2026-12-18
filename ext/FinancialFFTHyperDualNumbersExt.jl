module FinancialFFTHyperDualNumbersExt

using FinancialFFT, HyperDualNumbers, FFTW
import FinancialFFT: v_value_mod, brfft_mod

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
