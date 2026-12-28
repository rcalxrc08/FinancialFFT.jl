# The nodes of LewisMethod: given, or chosen at pricing time from a price tolerance (#48).
struct QuadratureGrid{num <: Number, num_1 <: Integer}
    A::num
    N::num_1
    function QuadratureGrid(A::num, N::num_1) where {num <: Number, num_1 <: Integer}
        check_lewis(A, N)
        return new{num, num_1}(A, N)
    end
end
struct QuadratureTolerance{num <: Real, num_1 <: Integer}
    ε::num
    N_max::num_1
    function QuadratureTolerance(ε::num, N_max::num_1) where {num <: Real, num_1 <: Integer}
        check_quadrature_tolerance(ε, N_max)
        return new{num, num_1}(ε, N_max)
    end
end
quadrature_grid(grid::QuadratureGrid, method, mcProcess, und, zero_rate, opt) = (grid.A, grid.N)

"""
    LewisMethod(A, N; mode = SerialMode())
    LewisMethod(ε; N_max = 2^20 + 1, mode = SerialMode())

Direct quadrature of the Lewis (2001) formula along the line `Im(u) = 1/2`: the integrand is evaluated
on `N` equally spaced nodes in `[-A, A]` and summed. No FFT and no interpolation are involved, so every
strike is priced exactly on its own and dual numbers, hyper-dual numbers, TaylorSeries, ForwardDiff, ReverseDiff, Zygote and Mooncake are supported.

With a tolerance `ε` (a float), `A` and `N` are chosen at pricing time, for the model, the maturity and the strikes,
so that the price error stays below `ε`; both come from the characteristic exponent:
- `A` (truncation): the tail beyond `A` of the modulus of the integrand, `|φ(v - i/2)|` times the Lewis weights,
  integrated numerically at the parameters of the model, gets `ε / 2`. It is an estimate (a quadrature of the modulus
  on `[1e-3, 1e6]`), not a rigorous bound.
- the step `2A / (N - 1)` (aliasing): the quadrature adds copies of the price at log-strike distances that are multiples of
  `L = 2π (N - 1) / (2A)`; for vanilla options they are bounded in closed form (no model), for binaries one side needs a
  Chernoff bound, i.e. the moment generating function `E[exp(p X_T)]` at real `p`. Each side gets `ε / 4`.
The choice evaluates the exponent 2048 times, about one and a half prices with the grid it picks (a Black–Scholes smile:
90 μs against 60 μs); for repeated pricing (a calibration),
resolve it once with `FinancialFFT.quadrature_grid` and pass `LewisMethod(A, N)`. The bounds do not cover the
rounding: `ε` must stay above the floor of the formula, about `eps() * max(S0, K)` (#40, #99).

# Arguments
- `A`: half-width of the frequency integration domain (`A > 0`).
- `N`: number of quadrature nodes (`N > 2`).
- `ε`: the price tolerance, an `AbstractFloat` (`ε > 0`): an integer argument is never read as a tolerance.
- `N_max` (keyword): the largest number of nodes the tolerance may ask for; more throws an `ArgumentError`.
- `mode` (keyword): the execution mode, `FinancialMonteCarlo.SerialMode()` (default) or `FinancialMonteCarlo.CudaMode()` with CUDA.jl loaded; `FinancialMonteCarlo.with_mode(method, mode)` changes it.
"""
struct LewisMethod{G <: Union{QuadratureGrid, QuadratureTolerance}, modeType <: FinancialMonteCarlo.AbstractMode} <: AbstractIntegralMethod
    grid::G
    mode::modeType
    function LewisMethod(grid::G, mode::modeType) where {G <: Union{QuadratureGrid, QuadratureTolerance}, modeType <: FinancialMonteCarlo.AbstractMode}
        return new{G, modeType}(grid, mode)
    end
end
LewisMethod(A::Number, N::Integer, mode::FinancialMonteCarlo.AbstractMode) = LewisMethod(QuadratureGrid(A, N), mode)
LewisMethod(A::Number, N::Integer; mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = LewisMethod(QuadratureGrid(A, N), mode)
LewisMethod(ε::AbstractFloat; N_max::Integer = 2^20 + 1, mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = LewisMethod(QuadratureTolerance(ε, N_max), mode)
export LewisMethod;

# quadrature_grid(method.grid, method, model, underlying, zero_rate, payoff): the half-width A and the number of nodes N
# that method uses for this model and payoff, the given ones or those its tolerance gives; LewisMethod(quadrature_grid(...)...)
# prices with them without choosing them again.
function quadrature_grid(grid::QuadratureTolerance, ::LewisMethod, model, und, zero_rate, opt)
    setup = lewis_error_setup(model, und, zero_rate, opt, grid.ε)
    A_min = truncation_frequency_bound(setup.modulus, setup.scale, setup.ε / 2, setup.ε)
    # The rule is trapezoidal (weight 1 on every node), so its copies sit at the multiples of L = 2π / h, h = 2A / (N - 1),
    # with weight 1, as for the Carr-Madan methods (#104). Weight 2 on the first copy covers the others: for
    # a vanilla option they decrease geometrically, by exp(-L / 2) < 1/2.
    L_min = lewis_aliasing_distance(setup, model, opt, 2 * one(setup.ε))
    return lewis_grid(A_min, L_min, grid)
end
# The nodes from the smallest half-width and the smallest distance of the copies.
function lewis_grid(A_min, L_min, grid::QuadratureTolerance)
    # constants for differentiation (ReverseDiff and Mooncake do not honor @ignore_derivatives), before the integer conversion
    A_min, L_min = ignore_derivatives_mod(A_min), ignore_derivatives_mod(L_min)
    # h <= 2π / L_min and A >= A_min with an odd N (the node 0 keeps its weight); the spare nodes go to A
    half = ceil(Int, A_min * L_min / twoπ)
    N = 2 * half + 1
    N > grid.N_max && throw(ArgumentError("a tolerance of $(grid.ε) needs $N nodes, more than N_max = $(grid.N_max)"))
    # not pi * half: an irrational times an integer is a Float64
    return half * (twoπ / L_min), N
end

function evaluate_integrand_lewis_v2(v, corr_adj, char_exp_v, ::FinancialMonteCarlo.EuropeanOption)
    corr_h = corr_adj / 2
    corr_im = corr_adj * im
    return @. FinancialFFT.exp_mod(corr_h + v * corr_im + char_exp_v) / (1 // 4 + v^2)
end

# Re[exp(z) / (1/2 + iv)] = Re[exp(z) (1/2 - iv)] / (1/4 + v²), z = (1/2 + iv) c + ψ.
# On the CPU (nodes in an Array) in complex form (#42): a binary price 1.8 times faster than with split real and
# imaginary arrays, and every back-end as fast or faster (Black–Scholes, LewisMethod(600, 20000): ForwardDiff 754 → 556 μs,
# Enzyme forward 969 → 490 μs, reverse 1226 → 839 μs, Mooncake 2856 → 2382 μs). On the device the split form stays: in
# complex form Zygote and Mooncake were 47-55% slower there (2026-12-04, MX150).
function evaluate_integrand_lewis_v2(v::Array, corr_adj, char_exp_v, ::FinancialMonteCarlo.BinaryEuropeanOption)
    corr_h = corr_adj / 2
    corr_im = corr_adj * im
    return @. real(exp_or_zero(corr_h + v * corr_im + char_exp_v) * complex(1 // 2, -v)) / (1 // 4 + v^2)
end
function evaluate_integrand_lewis_v2_scalar_binary(v, corr_adj, re1, im1)
    re_term = corr_adj / 2 + re1
    term_im = corr_adj * v + im1
    exp_re = exp_or_zero(re_term)
    sin_im, cos_im = sincos(term_im)
    return exp_re * (cos_im / 2 + sin_im * v) / (1 // 4 + v^2)
end
function evaluate_integrand_lewis_v2(v, corr_adj, char_exp_v, ::FinancialMonteCarlo.BinaryEuropeanOption)
    re_char_exp, im_char_exp = real.(char_exp_v), imag.(char_exp_v)
    return @. evaluate_integrand_lewis_v2_scalar_binary(v, corr_adj, re_char_exp, im_char_exp)
end

function convert_integral_result_to_price(discounted_sum_, _, _, df, opt::BinaryEuropeanOption)
    return df * ifelse(opt.isCall, discounted_sum_, 1 - discounted_sum_)
end

function convert_integral_result_to_price(discounted_sum, S0, dT, df, opt::EuropeanOption)
    S0_adj = S0 * exp(dT) / df
    diff_typed = S0_adj - opt.K
    return df * @muladd(ifelse(opt.isCall, diff_typed, zero(diff_typed)) + opt.K * (1 - discounted_sum))
end

function convert_integral_result_to_price_interf(dx_adj, discounted_sum, S0, dT, df, opt::EuropeanOptionSmile)
    S0_adj = S0 * exp(dT) / df
    zero_typed = zero(S0_adj + zero(eltype(opt.K)))
    return @. df * (ifelse(opt.isCall, S0_adj - opt.K, zero_typed) + opt.K * (1 - dx_adj * discounted_sum * invπ))
end

function convert_integral_result_to_price_interf(dx_adj, total_sum_lewis, S0, dT, df, opt::BinaryEuropeanOptionSmile)
    # the numbers first, as in carrmadan_lewis.jl: Zygote on the GPU in Float32
    discounted_sum = (dx_adj * invπ) .* total_sum_lewis
    return @. df * ifelse(opt.isCall, discounted_sum, 1 - discounted_sum)
end

function convert_integral_result_to_price_interf(dx_adj, total_sum_lewis, S0, dT, df, opt)
    #simplify the following
    discounted_sum = dx_adj * total_sum_lewis * invπ
    convert_integral_result_to_price(discounted_sum, S0, dT, df, opt)
end

# lw_integrate takes the characteristic exponent on the nodes v >= 0 of the quadrature, the nodes and their weights: the
# integrand is even in v (ψ(1/2 - iv) is the conjugate of ψ(1/2 + iv)), so each node stands for itself and its opposite,
# the node 0 (odd N) for itself only. Three arguments, not a struct: Enzyme asks for runtime activity on a struct that
# holds constant arrays (the nodes, kept by a plan) next to active ones (#94).
function lw_integrate(char_exp_v, v, weights, abstractPayoff, df, dT, dx_adj, S0, rT_corr)
    corr_adj = log(S0 / abstractPayoff.K) + rT_corr + dT
    total_sum_lewis = dot(weights, evaluate_integrand_lewis_v2(v, corr_adj, char_exp_v, abstractPayoff))
    return convert_integral_result_to_price_interf(dx_adj, total_sum_lewis, S0, dT, df, abstractPayoff)
end

# A smile outside SerialMode (on the GPU), as one broadcast over nodes and strikes. With c_k the log-moneyness term of
# strike k, the integrand is exp(c_k / 2) times a_j cos(v_j c_k + b_j), so exp(c_k / 2) leaves the sum over the nodes and
# each term costs one cos (issue #46):
# - vanilla: exp_mod((1/2 + iv) c + ψ) / (1/4 + v²) = exp(c / 2) exp(Re ψ) cos(v c + Im ψ) / (1/4 + v²);
# - binary: exp(c / 2 + Re ψ) (cos θ / 2 + v sin θ) / (1/4 + v²), θ = v c + Im ψ, and
#   cos θ / 2 + v sin θ = sqrt(1/4 + v²) cos(θ - atan(2v)).
# Everything is real: no tuples in the broadcast (Zygote on the GPU), and no arrays mixing real and complex numbers.
lewis_amplitudes_phases(v, char_exp_v, weights, ::VanillaPayoff) = (@. weights * exp_or_zero(real(char_exp_v)) / (1 // 4 + v^2)), imag.(char_exp_v)
lewis_amplitudes_phases(v, char_exp_v, weights, ::BinaryPayoff) = (@. weights * exp_or_zero(real(char_exp_v)) / sqrt(1 // 4 + v^2)), (@. imag(char_exp_v) - atan(2 * v))
function lw_integrate(char_exp_v, v, weights, abstractPayoff::SmilePayoff, df, dT, dx_adj, S0, rT_corr)
    corr_adj = @. log(S0 / abstractPayoff.K) + rT_corr + dT
    a, b = lewis_amplitudes_phases(v, char_exp_v, weights, abstractPayoff)
    total_sum_lewis = exp.(corr_adj ./ 2) .* phased_cos_sum(a, b, v, corr_adj)
    return convert_integral_result_to_price_interf(dx_adj, total_sum_lewis, S0, dT, df, abstractPayoff)
end

lw_integrate(char_exp_v, v, weights, abstractPayoff, df, dT, dx_adj, S0, rT_corr, ::FinancialMonteCarlo.AbstractMode) = lw_integrate(char_exp_v, v, weights, abstractPayoff, df, dT, dx_adj, S0, rT_corr)

# Coefficients C_j of the integrand, Re[exp((1/2 + i v_j) c) C_j] for c = log(S0 / K) + …, as real and imaginary parts:
# exp(ψ_j) / (1/4 + v_j²) for vanilla options, exp(ψ_j) / (1/2 + i v_j) for binary ones.
# The quadrature weights (1 or 2, so the products are exact) folded in: two arrays less per maturity (#111).
function lewis_coefficients(v, char_exp_v, weights, ::VanillaPayoff)
    w = @. weights * exp_or_zero(real(char_exp_v)) / (1 // 4 + v^2)
    sin_cos = @. sincos_mod(imag(char_exp_v))
    return (@. w * last(sin_cos)), (@. w * first(sin_cos))
end
function lewis_coefficients(v, char_exp_v, weights, ::BinaryPayoff)
    w = @. weights * exp_or_zero(real(char_exp_v)) / (1 // 4 + v^2)
    sin_cos = @. sincos_mod(imag(char_exp_v))
    return (@. w * (last(sin_cos) / 2 + v * first(sin_cos))), (@. w * (first(sin_cos) / 2 - v * last(sin_cos)))
end

# The nodes are equally spaced, v_j = v_0 + j h, so the sum over them is exp(c/2) Re[exp(i v_0 c) Σ_j C_j exp(i j h c)]:
# on the CPU each strike of a smile sums it with the Clenshaw recurrence, one sincos per strike instead of an exp and a cos per
# node and strike (a single option keeps the broadcast, as cheap). At the money h c is close to 0, hence Reinsch's form.
function lw_integrate(char_exp_v, v, weights, abstractPayoff::SmilePayoff, df, dT, dx_adj, S0, rT_corr, ::FinancialMonteCarlo.SerialMode)
    corr_adj = @. log(S0 / abstractPayoff.K) + rT_corr + dT
    c_re, c_im = lewis_coefficients(v, char_exp_v, weights, abstractPayoff)
    c_re_sum, c_im_sum = clenshaw_trim(c_re, c_im)
    v_0 = first(v)
    h = (last(v) - v_0) / (length(v) - 1)
    # Re[exp(i v_0 c) S(h c)] at every strike, the strikes four at a time (#118)
    total_sum_lewis = exp.(corr_adj ./ 2) .* clenshaw_exp_sums(c_re_sum, c_im_sum, h .* corr_adj, v_0 .* corr_adj)
    return convert_integral_result_to_price_interf(dx_adj, total_sum_lewis, S0, dT, df, abstractPayoff)
end

# The n_half nodes of [0, A] among the N symmetric ones (2j - (N - 1)) A / (N - 1), and their weights (the node 0 counts
# once): constants for differentiation, in a function marked @non_differentiable and called without a closure (a
# ChainRulesCore.@ignore_derivatives block costs Zygote ~2.4 μs, #98), as quadrature_grid.
function lewis_nodes(A, N, n_half, mode)
    j = (N-n_half):(N-1)
    # a comprehension: collect of the broadcast copied an array it had already built (#111)
    return adapt_array([(2 * j_ - (N - 1)) * (A / (N - 1)) for j_ in j], mode), PatternVector(n_half, InitialValuePattern(Int8(isodd(N) ? 1 : 2), Int8(2)))
end
ChainRulesCore.@non_differentiable quadrature_grid(::Any, ::Any, ::Any, ::Any, ::Any, ::Any)
ChainRulesCore.@non_differentiable lewis_nodes(::Any, ::Any, ::Any, ::Any)

"""
    pricer(mcProcess, underlying, zero_rate, method, payoff)

Prices `payoff` under `mcProcess` with the Fourier method `method`
(`LewisMethod`, `CosMethod`, `CarrMadanLewisMethod`, `CarrMadanMethod`, `CosDensityMethod` or `FFTDensityInverter`).

# Arguments
- `mcProcess`: a `FinancialMonteCarlo.BaseProcess`, e.g. `BlackScholesProcess(σ)`.
- `underlying`: the `Underlying(S0, d)` (spot and dividends) priced under it.
- `zero_rate`: a `FinancialMonteCarlo.AbstractZeroRateCurve`, e.g. `ZeroRate(r)`.
- `method`: the configuration of the numerical method.
- `payoff`: an `EuropeanOption` or a `BinaryEuropeanOption`, a smile (`EuropeanOptionSmile`,
  `BinaryEuropeanOptionSmile`, several strikes sharing the same maturity). Options with different maturities are
  priced by broadcasting, `pricer.(mcProcess, underlying, zero_rate, method, payoffs)`.

The method carries the execution mode (the `mode` keyword of its constructor): in `FinancialMonteCarlo.CudaMode()` the
strikes of a smile are moved to the GPU, wherever they are, and its prices stay there.

Returns a price, or a vector of prices for smiles.
"""
function pricer(mcProcess::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve, method::FinancialFFT.LewisMethod, abstractPayoff_::FourierPayoff)
    mode = FinancialMonteCarlo.execution_mode(method)
    abstractPayoff = FinancialMonteCarlo.to_mode(abstractPayoff_, mode)
    # constants for differentiation, from functions marked @non_differentiable (no closure for Zygote to trace, #98)
    A_grid, N = quadrature_grid(method.grid, method, mcProcess, und, zero_rate, abstractPayoff)
    FT = lewis_float_type(mcProcess, und, zero_rate, abstractPayoff.T)
    A = to_float_type(FT, A_grid)
    v, weights = lewis_nodes(A, N, cld(N, 2), mode)
    return lewis_price(mcProcess, und, zero_rate, abstractPayoff, lewis_exponent(v, mcProcess, abstractPayoff.T), v, weights, A / (N - 1), mode)
end

# Rebase a ShiftedProcess and shift every strike by the deterministic forward component.  This
# is valid for every inner model and every Fourier method: S_T = X_T + alpha * F_T.
function shifted_pricing_inputs(model::FinancialMonteCarlo.ShiftedProcess, und, zero_rate, T)
    S0 = und.S0
    rT = FinancialMonteCarlo.integral(zero_rate.r, T)
    dT = FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T)
    alpha = model.α
    F = S0 * exp(rT - dT)
    rebased = FinancialMonteCarlo.Underlying((1 - alpha) * S0, FinancialMonteCarlo.dividend(und))
    return F, rebased
end

function pricer(model::FinancialMonteCarlo.ShiftedProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve,
        method::AbstractFFTMethod, opt::EuropeanOption)
    T = opt.T
    F, rebased = shifted_pricing_inputs(model, und, zero_rate, T)
    shifted_K = opt.K - model.α * F
    shifted_K <= 0 && return exp(-FinancialMonteCarlo.integral(zero_rate.r, T)) *
        ifelse(opt.isCall, (1 - model.α) * F - shifted_K, zero(shifted_K))
    return pricer(model.model, rebased, zero_rate, method, EuropeanOption(T, shifted_K, opt.isCall))
end

function pricer(model::FinancialMonteCarlo.ShiftedProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve,
        method::AbstractFFTMethod, opt::EuropeanOptionSmile)
    T = opt.T
    F, rebased = shifted_pricing_inputs(model, und, zero_rate, T)
    shifted_K = @. opt.K - model.α * F
    floor_K = @. max(shifted_K, eps(eltype(shifted_K)))
    inner = pricer(model.model, rebased, zero_rate, method,
        EuropeanOptionSmile(T, floor_K, opt.isCall))
    df = exp(-FinancialMonteCarlo.integral(zero_rate.r, T))
    direct = @. df * ifelse(opt.isCall, (1 - model.α) * F - shifted_K, zero(shifted_K))
    return @. ifelse(shifted_K > 0, inner, direct)
end

function pricer(model::FinancialMonteCarlo.ShiftedProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve,
        method::AbstractFFTMethod, opt::BinaryEuropeanOption)
    T = opt.T
    F, rebased = shifted_pricing_inputs(model, und, zero_rate, T)
    shifted_K = opt.K - model.α * F
    shifted_K <= 0 && return exp(-FinancialMonteCarlo.integral(zero_rate.r, T)) *
        ifelse(opt.isCall, one(shifted_K), zero(shifted_K))
    return pricer(model.model, rebased, zero_rate, method, BinaryEuropeanOption(T, shifted_K, opt.isCall))
end

function pricer(model::FinancialMonteCarlo.ShiftedProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve,
        method::AbstractFFTMethod, opt::BinaryEuropeanOptionSmile)
    T = opt.T
    F, rebased = shifted_pricing_inputs(model, und, zero_rate, T)
    shifted_K = @. opt.K - model.α * F
    floor_K = @. max(shifted_K, eps(eltype(shifted_K)))
    inner = pricer(model.model, rebased, zero_rate, method,
        BinaryEuropeanOptionSmile(T, floor_K, opt.isCall))
    df = exp(-FinancialMonteCarlo.integral(zero_rate.r, T))
    direct = @. df * ifelse(opt.isCall, one(shifted_K), zero(shifted_K))
    return @. ifelse(shifted_K > 0, inner, direct)
end
# The floating-point type of the nodes for a payoff of maturity T.
lewis_float_type(mcProcess, und, zero_rate, T) = float_type(und.S0, FinancialMonteCarlo.integral(zero_rate.r, T), FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T), FinancialFFT.characteristic_exponent_i(1, mcProcess, T))
ChainRulesCore.@non_differentiable lewis_float_type(::Any, ::Any, ::Any, ::Any)
# The exponent on the line of integration, log E[exp((1/2 + iv) X_T)] at the nodes v.
function lewis_exponent(v, mcProcess, T)
    # a float one_half: a Rational added to a complex number in a lazy argument slows the vectorised exponent down
    one_half = one(eltype(v)) / 2
    return @. FinancialFFT.characteristic_exponent_i(complex(one_half, v), mcProcess, T)
end
# Its arguments, constants for differentiation.
lewis_arguments(v) = complex.(one(eltype(v)) / 2, v)
ChainRulesCore.@non_differentiable lewis_arguments(::Any)
# The price from the exponent at the nodes v, dx_adj = A / (N - 1) half their spacing: the kernel of pricer and of a plan (plans.jl).
# Quadrature: rectangle rule on [-A, A], every node with weight 1 (the trapezoidal rule but for the half weights of the
# end nodes ±A, where the integrand is negligible); for an integrand analytic in a strip it converges geometrically in N,
# until the truncation at ±A. The N nodes (2j - (N - 1)) A / (N - 1), j = 0, …, N - 1, are symmetric: only the cld(N, 2)
# of them in [0, A] are evaluated.
function lewis_price(mcProcess, und, zero_rate, abstractPayoff, char_exp_v, v, weights, dx_adj, mode)
    T = abstractPayoff.T
    rT = FinancialMonteCarlo.integral(zero_rate.r, T)
    dT = -FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T)
    corr = FinancialFFT.characteristic_exponent_i(1, mcProcess, T)
    return lw_integrate(char_exp_v, v, weights, abstractPayoff, exp(-rT), dT, dx_adj, und.S0, rT - corr, mode)
end
