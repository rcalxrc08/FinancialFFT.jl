"""
    CarrMadanLewisMethod(A, Npow; mode = SerialMode())
    CarrMadanLewisMethod(ε; Npow_max = 23, mode = SerialMode())

FFT evaluation of the Lewis (2001) formula: the integrand along the line `Im(u) = 1/2` is sampled
on `[0, A)` with `2^Npow` nodes and trapezoidal weights, and a non-uniform FFT (a complex-to-real FFT of length `2^(Npow + 2)` and a sum over the 32
points around each strike, 16 in `Float32`) evaluates the sum at the requested strikes, to rounding: these are the prices of [`LewisMethod`](@ref) on the
same nodes, in a time that grows with the nodes plus the strikes and not with their product.
Supports `EuropeanOption`, `BinaryEuropeanOption` and their smiles.

With a tolerance `ε`, `A` and `Npow` are chosen at pricing time so that the error of the prices is below `ε`, as for
[`CarrMadanMethod`](@ref).

# Arguments
- `A`: upper bound of the frequency integration domain (`A > 0`).
- `Npow`: base-2 logarithm of the number of FFT nodes (`2 < Npow < 24`).
- `ε`: tolerance on the prices (`ε > 0`); `Npow_max`: the largest `Npow` allowed.
- `mode` (keyword): the execution mode, `FinancialMonteCarlo.SerialMode()` (default) or `FinancialMonteCarlo.CudaMode()` with CUDA.jl loaded; `FinancialMonteCarlo.with_mode(method, mode)` changes it.
"""
struct CarrMadanLewisMethod{G <: Union{FFTGrid, Tolerance}, modeType <: FinancialMonteCarlo.AbstractMode} <: AbstractFFTMethod{G}
    grid::G
    mode::modeType
end
CarrMadanLewisMethod(A::Number, Npow::Integer; mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = CarrMadanLewisMethod(FFTGrid(A, Npow), mode)
CarrMadanLewisMethod(ε::Real; Npow_max::Integer = 23, mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = CarrMadanLewisMethod(Tolerance(ε, Npow_max, nothing, check_npow_max), mode)

export CarrMadanLewisMethod;
# The binary call is minus the strike derivative of the Lewis formula: abs2(x_im) becomes x_im, and sqrt(S0 * K) becomes sqrt(S0 / K).
lewis_denominator(::VanillaPayoff) = abs2
lewis_denominator(::BinaryPayoff) = identity
carr_madan_lewis_call(integral, S0, dT, opt::VanillaPayoff) = @. S0 * exp(dT) - sqrt(S0 * opt.K) * integral
carr_madan_lewis_call(integral, S0, _, opt::BinaryPayoff) = @. sqrt(S0 / opt.K) * integral
# 1 / den(1/2 + ix), a function of x chosen by the payoff, so that the payoff (which holds host arrays) stays out of device
# kernels: a real division for a vanilla option, one real division (inv_denominator) for a binary.
vanilla_lewis_inverse_denominator(x) = inv(1 // 4 + x^2)
binary_lewis_inverse_denominator(x) = inv_denominator(1 // 2 + x * im)
lewis_inverse_denominator(::VanillaPayoff) = vanilla_lewis_inverse_denominator
lewis_inverse_denominator(::BinaryPayoff) = binary_lewis_inverse_denominator

function pricer(mcProcess::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve, method::CarrMadanLewisMethod{<:FFTGrid}, opt_::FourierPayoff)
    mode = FinancialMonteCarlo.execution_mode(method)
    opt = FinancialMonteCarlo.to_mode(opt_, mode)
    Npow = method.grid.Npow
    A = to_float_type(fft_float_type(und, zero_rate, opt.T), method.grid.A)
    x = fft_nodes(A, 2^Npow, mode)
    # the exponent on the line of LewisMethod, at the nodes of the FFT
    return carr_madan_lewis_price(mcProcess, und, zero_rate, opt, lewis_exponent(x, mcProcess, opt.T), x, A, 4 * 2^Npow)
end
# The constant weights on the nodes x: dx / 2, 1 / den(1/2 + ix) and the weight of the sum at the strikes.
function carr_madan_lewis_weights(x, dx, dk, inverse_denominator)
    dx_2 = dx / 2
    return @. dx_2 * gridding_weight(x, dk) * inverse_denominator(x)
end
ChainRulesCore.@non_differentiable carr_madan_lewis_weights(::Any, ::Any, ::Any, ::Any)
# The price from the exponent ψ at the N nodes x = 0, dx, …, A - dx: the kernel of pricer and of a plan (plans.jl). transform is
# the length 4N of the FFT, or its kept plans (RealTransform).
function carr_madan_lewis_price(mcProcess, und, zero_rate, opt, ψ, x, A, transform)
    T = opt.T
    S0 = und.S0
    dT = -FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T)
    rT = FinancialMonteCarlo.integral(zero_rate.r, T)
    correction = rT + dT - FinancialFFT.characteristic_exponent_i(1, mcProcess, T)
    # Quadrature: the trapezoidal rule on the nodes x_j = j dx, weights (1/2, 1, 1, …) dx, as in Carr-Madan (#104: the
    # integrand is even in x and has decayed at A, so the rule errs only by aliasing, at the multiples of 2π / dx), and the same
    # complex-to-real transform with its sum at the strikes (gridding.jl, #43, #165).
    dk = pi / (2 * A)
    weights = carr_madan_lewis_weights(x, A / length(x), dk, lewis_inverse_denominator(opt))
    # correction (1/2 + ix) + ψ(1/2 + ix): the real constant correction / 2 leaves the FFT and joins the factor of the
    # integral. brfft_mod has the sign +i: the conjugate entries give the DFT, which is real.
    coefficients = @. conj(weights * exp_or_zero(ψ + x * im * correction))
    values = brfft_mod(vcat(coefficients, gridding_zeros(coefficients)), transform)
    # the factor outside the broadcast: a product of three with an irrational and Float32 does not compile under Zygote on the GPU (#160)
    factor = exp(correction / 2 - rT) * invπ
    integral = @. factor * $grid_sum(values, dk, log(opt.K / S0))
    return call_to_put(carr_madan_lewis_call(integral, S0, dT, opt), S0 * exp(dT), exp(-rT), opt)
end
