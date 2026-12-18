module FinancialFFTReverseDiffExt

using FinancialFFT, FinancialMonteCarlo, ReverseDiff, FFTW
import FinancialFFT: v_value_mod, brfft_mod, brfft_adjoint

function v_value_mod(s::ReverseDiff.TrackedReal)
    return ReverseDiff.value(s)
end

# The vectorised exponents of Black-Scholes and Merton square their complex argument with ^, which fails on a complex of
# tracked reals (Base promotes the exponent to a tracked real and cannot convert it back to an integer): reached since the
# COS frequencies carry derivatives (#64). Under ReverseDiff they map the scalar exponents, whose squares are products.
FinancialFFT.characteristic_exponent_vi(imv::Base.Broadcast.Broadcasted{<:ReverseDiff.TrackedStyle}, mcProcess::FinancialMonteCarlo.BlackScholesProcess, T = true) = map(z -> FinancialFFT.characteristic_exponent_i(z, mcProcess) * T, Base.materialize(imv))
FinancialFFT.characteristic_exponent_vi(imv::Base.Broadcast.Broadcasted{<:ReverseDiff.TrackedStyle}, mcProcess::FinancialMonteCarlo.MertonProcess, T = true) = map(z -> FinancialFFT.characteristic_exponent_i(z, mcProcess) * T, Base.materialize(imv))

# ReverseDiff tracks real numbers only, so the input of brfft is a vector of complex numbers with tracked parts, that
# FFTW cannot plan: brfft is recorded as a single instruction of the tape, on the real and imaginary parts, with the
# adjoint of brfft_mod; its output is real. The cache holds n and the plans.
function brfft_mod(x::AbstractVector{<:Complex{<:ReverseDiff.TrackedReal{V, D}}}, n::Integer) where {V, D}
    x_re, x_im = real.(x), imag.(x)
    tp = ReverseDiff.tape(x_re, x_im)
    x_value = complex.(ReverseDiff.value(x_re), ReverseDiff.value(x_im))
    plan_b = plan_brfft(x_value, n)
    y_value = plan_b * x_value
    y = ReverseDiff.track(y_value, D, tp)
    ReverseDiff.record!(tp, ReverseDiff.SpecialInstruction, brfft_mod, (x_re, x_im), y, (n, plan_b, plan_rfft(y_value)))
    # the output is real: the TrackedArray itself, whose broadcasts are recorded as one instruction each
    return y
end

function ReverseDiff.special_reverse_exec!(instruction::ReverseDiff.SpecialInstruction{typeof(brfft_mod)})
    x_re, x_im = instruction.input
    y = instruction.output
    n, _, plan_r = instruction.cache
    x_bar = brfft_adjoint(ReverseDiff.deriv(y), n, plan_r)
    ReverseDiff.increment_deriv!(x_re, real(x_bar))
    ReverseDiff.increment_deriv!(x_im, imag(x_bar))
    ReverseDiff.unseed!(y)
    return nothing
end

function ReverseDiff.special_forward_exec!(instruction::ReverseDiff.SpecialInstruction{typeof(brfft_mod)})
    x_re, x_im = instruction.input
    ReverseDiff.pull_value!(x_re)
    ReverseDiff.pull_value!(x_im)
    ReverseDiff.value!(instruction.output, instruction.cache[2] * complex.(ReverseDiff.value(x_re), ReverseDiff.value(x_im)))
    return nothing
end

end
