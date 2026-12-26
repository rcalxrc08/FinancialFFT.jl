# The grid of the Carr-Madan methods: given (A, Npow), or computed at pricing time from a price tolerance, when the model
# and the strikes are known (fft_parameters.jl). fft_grid returns (A, Npow).
struct FFTGrid{num <: Number, num_1 <: Integer}
    A::num
    Npow::num_1
    function FFTGrid(A::num, Npow::num_1) where {num <: Number, num_1 <: Integer}
        check_fft_grid(A, Npow)
        return new{num, num_1}(A, Npow)
    end
end
struct FFTTolerance{num <: Real, num_1 <: Integer}
    ε::num
    Npow_max::num_1
    function FFTTolerance(ε::num, Npow_max::num_1) where {num <: Real, num_1 <: Integer}
        check_fft_tolerance(ε, Npow_max)
        return new{num, num_1}(ε, Npow_max)
    end
end
fft_grid(grid::FFTGrid, method, mcProcess, und, zero_rate, opt) = (grid.A, grid.Npow)

"""
    CarrMadanMethod(A, Npow, α = 0.75; mode = SerialMode())
    CarrMadanMethod(ε; α = 0.75, Npow_max = 23, mode = SerialMode())

Carr–Madan (1999) FFT method. The damped call transform is integrated with the trapezoidal rule
on the frequency grid `v ∈ [0, A)` with `2^Npow` nodes, a single complex-to-real FFT of length `2^(Npow + 1)` returns
call prices on a log-strike grid of step `π / A`, and prices at the requested strikes are interpolated on it with six-point Lagrange polynomials.
Supports `EuropeanOption`, `BinaryEuropeanOption` and their smiles.

With a tolerance `ε`, `A` and `Npow` are chosen at pricing time, for the model and the strikes of the payoff, so that the
error of the prices is below `ε`: from bounds on the interpolation, truncation and aliasing errors, computed in the float
type of the inputs. The bounds do not cover rounding (`ε` must be above the rounding floor of that type), the
parameters are constants for differentiation, and pricing throws an `ArgumentError` when more than `2^Npow_max` nodes are
needed. Choosing them costs about one price: for a model priced many times, compute them once and pass `(A, Npow)`.

# Arguments
- `A`: upper bound of the frequency integration domain (`A > 0`). The strike grid has step `π / A`; since 0.10.2 (whose
  step is half that of before), `(A / 2, Npow - 1)` gives the prices of `(A, Npow)` in earlier versions, faster.
- `Npow`: base-2 logarithm of the number of FFT nodes (`2 < Npow < 24`).
- `α`: damping exponent (`α > 0`). It needs `E[S^(1 + α)]` to be finite, so it is capped halfway between 1 and the
  exponential moment bound of the model. The frequency step `A / 2^Npow` must be small with respect to the capped value.
- `ε`: tolerance on the prices (`ε > 0`); `Npow_max`: the largest `Npow` allowed.
- `mode` (keyword): the execution mode, `FinancialMonteCarlo.SerialMode()` (default) or `FinancialMonteCarlo.CudaMode()` with CUDA.jl loaded; `FinancialMonteCarlo.with_mode(method, mode)` changes it.
"""
struct CarrMadanMethod{G <: Union{FFTGrid, FFTTolerance}, num_2 <: Number, modeType <: FinancialMonteCarlo.AbstractMode} <: AbstractFFTMethod
    grid::G
    α::num_2
    mode::modeType
    function CarrMadanMethod(grid::G, α::num_2, mode::modeType) where {G <: Union{FFTGrid, FFTTolerance}, num_2 <: Number, modeType <: FinancialMonteCarlo.AbstractMode}
        check_damping(α)
        return new{G, num_2, modeType}(grid, α, mode)
    end
end
CarrMadanMethod(A::Number, Npow::Integer, α::Number = 0.75; mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = CarrMadanMethod(FFTGrid(A, Npow), α, mode)
CarrMadanMethod(ε::Real; α::Number = 0.75, Npow_max::Integer = 23, mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = CarrMadanMethod(FFTTolerance(ε, Npow_max), α, mode)
export CarrMadanMethod;

# E[S^(1 + α)] must be finite: 1 + α stays at most halfway between 1 and the exponential moment bound of the upper tail.
carr_madan_damping(mcProcess, T, α) = min(α, convert(typeof(α), (exponential_moment_bound(mcProcess, 1, v_value_mod(T)) - 1) / 2))
# The binary call is minus the strike derivative of the call: α + iv leaves the denominator of the transform, and the
# price is divided by K.
carr_madan_factor(::VanillaPayoff) = identity
carr_madan_factor(::BinaryPayoff) = one
carr_madan_call(price, ::VanillaPayoff) = price
carr_madan_call(price, opt::BinaryPayoff) = @. price / opt.K
# 1 / z as conj(z) / |z|², with one real division: z is a denominator of the transforms, far from 0 and from overflow.
inv_denominator(z) = conj(z) * inv(abs2(z))
# Quadrature: the trapezoidal rule on the nodes v_j = j dx, weights (1/2, 1, 1, …) dx (the end weight at A is dropped,
# where the integrand has decayed). The real part of the integrand is even in v, so this is the trapezoidal rule on the
# whole line, which for an integrand analytic in a strip and decayed at A errs only by aliasing: copies of the price at the
# multiples of the period 2b = 2π / dx of the strike grid, decreasing exponentially in b. Simpson's weights, which this
# replaced (#104), are (4 T_dx - T_2dx) / 3 and add copies at the odd multiples of b with weight -1/3: they needed one
# more power of two for the same accuracy (measured on six models, #104). Neither rule is what limits the prices at a
# fixed A: the log-strike step, fixed by A whatever Npow, sets the error of the 6-point interpolation in the strike (#88).
# The rule on the whole line, Σ_{|j| < N} c_j exp(-i v_j k) with c_{-j} = conj(c_j), is real at every k: on the 2N strikes
# -b + j π / A it is the DFT of length 2N of a Hermitian vector given by its N + 1 entries c_0, …, c_N (c_N = 0, the
# dropped end), a complex-to-real transform (brfft_mod, #43). Its real part on every other strike is what the complex FFT
# of length N it replaced gave, and the strike step halves to π / A: the six-point interpolation
# errs 2^6 times less (40-60 times measured on Black-Scholes and Variance Gamma). Each c_j, j > 0, carries half the
# weight dx of the rule on [0, A), its conjugate the other half; c_0 is real and keeps its dx / 2: dx / 2 on every node.
hermitian_trapezoid_signs(N1) = PatternVector(N1, EvenOddPattern(Int8(1), Int8(-1))), PatternVector(N1, FinalValuePattern(Int8(1), Int8(0)))
ChainRulesCore.@non_differentiable hermitian_trapezoid_signs(::Any)
# The constant weights of the Carr-Madan transform on the N + 1 nodes v: signs (-1)^j, dx / 2 (0 at the dropped end) and
# 1 / ((α + iv) (1 + α + iv)), with α + iv dropped by den = one for a binary. In a loop of their own, which vectorises:
# faster, as measured, than computing them in the broadcast of the exponential.
function carr_madan_weights(v, alfa, dx, den)
    one_minus_one, dropped_end = hermitian_trapezoid_signs(length(v))
    dx_2 = dx / 2
    return @. one_minus_one * dropped_end * dx_2 * inv_denominator(den(v * im + alfa) * (alfa + 1 + v * im))
end

# The N + 1 nodes k dx of the Hermitian half, the last one (A) with weight 0. A vector, not a float range: Enzyme, which
# ignores @ignore_derivatives, fails on the TwicePrecision of a float range even with constant inputs
# (EnzymeAD/Enzyme.jl#4016; Mooncake with active ones, see fft_density.jl). k * dx is rounded once, as the range is.
function fft_nodes(A, N, mode)
    dx = A / N
    return adapt_array([k * dx for k = 0:N], mode)
end
ChainRulesCore.@non_differentiable fft_nodes(::Any, ::Any, ::Any)
ChainRulesCore.@non_differentiable fft_grid(::Any, ::Any, ::Any, ::Any, ::Any, ::Any)
ChainRulesCore.@non_differentiable carr_madan_damping(::Any, ::Any, ::Any)
ChainRulesCore.@non_differentiable carr_madan_weights(::Any, ::Any, ::Any, ::Any)
# The floating-point type of the grid of the Carr-Madan methods for a payoff of maturity T.
fft_float_type(und, zero_rate, T) = float_type(und.S0, FinancialMonteCarlo.integral(zero_rate.r, T), FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T), T)
ChainRulesCore.@non_differentiable fft_float_type(::Any, ::Any, ::Any)

function pricer(mcProcess::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve, method::CarrMadanMethod, opt_::FourierPayoff)
    mode = FinancialMonteCarlo.execution_mode(method)
    # the strikes of a smile go to the device of the mode, wherever they are
    opt = FinancialMonteCarlo.to_mode(opt_, mode)
    A_grid, Npow = fft_grid(method.grid, method, mcProcess, und, zero_rate, opt)
    FT = fft_float_type(und, zero_rate, opt.T)
    A = to_float_type(FT, A_grid)
    v = fft_nodes(A, 2^Npow, mode)
    alfa = carr_madan_damping(mcProcess, opt.T, to_float_type(FT, method.α))
    return carr_madan_price(mcProcess, und, zero_rate, opt, carr_madan_exponent(v, alfa, mcProcess, opt.T), v, alfa, A, 2 * 2^Npow)
end
# The exponent in 1 + α + iv at the nodes v.
carr_madan_exponent(v, alfa, mcProcess, T) = @. FinancialFFT.characteristic_exponent_i(v * im + (1 + alfa), mcProcess, T)
# Its arguments, constants for differentiation.
carr_madan_arguments(v, alfa) = @. v * im + (1 + alfa)
ChainRulesCore.@non_differentiable carr_madan_arguments(::Any, ::Any)
# The price from the exponent ψ at the nodes v = 0, dx, …, A: the kernel of pricer and of a plan (plans.jl). transform is
# the length 2N of the FFT, or its kept plans (RealTransform).
function carr_madan_price(mcProcess, und, zero_rate, opt, ψ, v, alfa, A, transform)
    N = transform_length(transform) ÷ 2
    T = opt.T
    S0 = und.S0
    rT = FinancialMonteCarlo.integral(zero_rate.r, T)
    dT = FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T)
    corr = FinancialFFT.characteristic_exponent_i(1, mcProcess, T)
    # the strike step of the transform of length 2N
    dk = pi / A
    # not pi * N / A: an irrational times an integer is a Float64
    b = N * (pi / A)
    drift_rd = rT - dT
    # transform of exp(α k) C(k): E[exp((1 + α + iv) X)] / ((α + iv) (1 + α + iv)), i.e. the exponent evaluated in
    # 1 + α + iv. The factors that do not depend on the model are constant weights (the signs (-1)^j that centre the strike
    # grid, dx / 2, the inverse of the denominator with one real division), on floats even when the exponent is a dual.
    weights = carr_madan_weights(v, alfa, A / N, carr_madan_factor(opt))
    # exponent ψ(1 + α + iv) - (1 + α + iv) corr + i v drift: its real constant -(1 + α) corr leaves the FFT (which is
    # linear) and joins the factor of the prices
    drift_corr = drift_rd - corr
    # brfft_mod has the sign +i: the conjugate entries give the DFT, which is real
    y = brfft_mod((@. conj(weights * exp_or_zero(ψ + v * im * drift_corr))), transform)
    z_T = @. y * invπ

    # prices on the log-strike grid -b + dk j, j = 0, …, 2N - 1
    k_interp = @. log(opt.K / S0)
    prices = @. S0 * exp(-dT - (1 + alfa) * corr - alfa * (k_interp - drift_rd)) * $grid_interpolate(z_T, -b, dk, k_interp)
    return call_to_put(carr_madan_call(prices, opt), S0 * exp(-dT), exp(-rT), opt)
end
