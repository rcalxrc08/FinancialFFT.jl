module FinancialFFTDualNumbersExt

using FinancialFFT, DualNumbers, FFTW
import FinancialFFT: v_value_mod, sincos_mod, brfft_mod

# DualNumbers has no sincos. sin and cos of a dual each need both sin and cos of its value (one for the value, the other
# for the derivative): one sincos of the value gives the two.
function sincos_mod(x::Dual)
    s, c = sincos(x.value)
    return Dual(s, c * x.epsilon), Dual(c, -s * x.epsilon)
end

function v_value_mod(s::Dual)
    return s.value
end

# brfft is linear: one transform for the value and one for the derivative, with one plan, whose outputs are real.
function brfft_mod(x::AbstractVector{T}, n::Integer) where {T <: Dual{<:Complex}}
    value, epsilon = DualNumbers.value.(x), DualNumbers.epsilon.(x)
    plan = plan_brfft(value, n)
    return dual.(plan * value, plan * epsilon)
end

end
