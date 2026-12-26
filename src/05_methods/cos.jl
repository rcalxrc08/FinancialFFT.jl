# The number of terms of CosMethod (and the tail probability of its range): given, or chosen at pricing time from a price
# tolerance (#48).
struct CosTerms{num_1 <: Integer, num_2 <: Union{Nothing, Real}}
    N::num_1
    # the tail probability of each side of the range, or nothing for 1e-14 (scaled by the machine epsilon of the type)
    tail::num_2
    function CosTerms(N::num_1, tail::num_2 = nothing) where {num_1 <: Integer, num_2 <: Union{Nothing, Real}}
        check_nodes(N)
        check_cos_tail(tail)
        return new{num_1, num_2}(N, tail)
    end
end
# The terms and the tail that a pricing plan chose from a tolerance, with the optima of the range at the parameters of that choice:
# the searches at other parameters start there (D-027).
struct CosPlannedTerms{num_1 <: Integer, num_2 <: Real}
    N::num_1
    tail::num_2
    lower::KeptOptimum{num_2}
    upper::KeptOptimum{num_2}
end
struct CosTolerance{num <: Real, num_1 <: Integer, num_2 <: Union{Nothing, Real}}
    ε::num
    N_max::num_1
    # the tolerance of the relative derivatives θ ∂V/∂θ, or nothing for the price alone (#148)
    gradient_tolerance::num_2
    function CosTolerance(ε::num, N_max::num_1, gradient_tolerance::num_2 = nothing) where {num <: Real, num_1 <: Integer, num_2 <: Union{Nothing, Real}}
        check_quadrature_tolerance(ε, N_max)
        check_gradient_tolerance(gradient_tolerance)
        return new{num, num_1, num_2}(ε, N_max, gradient_tolerance)
    end
end

"""
    CosMethod(N; tail = nothing, mode = SerialMode())
    CosMethod(ε; gradient_tolerance = nothing, N_max = 2^20, mode = SerialMode())

Fourier-cosine expansion method of Fang & Oosterlee (2008). The density of the log-price is expanded on
a truncation interval `[a, b]` with the cosine terms `k = 0, …, N`; the interval is computed from a
Chernoff bound on the tails of the process (see [Truncation range](@ref)), so no range parameter is needed.
The expansion is on the put, and calls follow from parity: a call needs no information on the right tail of the process.

With a tolerance `ε` (a float), the number of terms and the tail probability of the range are chosen at pricing time, for
the model, the maturity and the strikes, so that the price error stays below `ε`; both come from the characteristic
function `φ`:
- the range: the mass outside it changes the price by at most that mass times the discounted strike, and gets `ε / 2`.
- `N` (series truncation): the terms beyond `N` are below `|φ(u_k)|` times an envelope of the cosine coefficients of
  the put (decaying like `1 / u²`, like `1 / u` for a binary), at the frequencies `u_k = k π / (b - a)`. Their sum is
  estimated by the integral of this product beyond `u_N` (at the parameters of the model, an estimate rather than a
  rigorous bound) and gets `ε / 2`. A wide range (heavy tails, such as Kou with rare up jumps) or a slowly decaying `φ`
  (a short maturity, a small variance) asks for more terms.

The derivatives of the price converge more slowly than the price: each term gains a factor of about its frequency, so the
gradient of a price with an error of `ε` may err by tens of `ε`. `gradient_tolerance` sizes the series for the first
derivatives too: the error of `θ ∂V/∂θ` (a relative change of the spot, a rate or a parameter of the model, in units of
the price) stays below it. It is an estimate, like the bound on the price series, not a certificate.

The choice costs about one price; for repeated pricing resolve it once with `FinancialFFT.cos_fixed_method`, which
returns the `CosMethod(N; tail)` that prices as the tolerance does at those parameters. The bounds do not cover the
rounding: `ε` must stay above the floor of the formula.

The range keeps its derivatives (#64): they are those of the price as computed, so a looser `tail` (fewer terms for
the same series accuracy, at the cost of the truncated mass) still gives the derivatives of the prices it computes.

# Arguments
- `N`: number of cosine terms (`N > 2`).
- `tail` (keyword): the tail probability of each side of the truncation range, in `(0, 1)`; `nothing` (default) for
  `1e-14`, scaled by the machine epsilon of the float type. A looser tail narrows the range, so fewer terms reach the
  same accuracy of the series; the mass outside the range then bounds the error (about `tail` times the strike).
- `ε`: the price tolerance, an `AbstractFloat` (`ε > 0`): an integer argument is never read as a tolerance.
- `gradient_tolerance` (keyword, with `ε`): the tolerance of the relative first derivatives `θ ∂V/∂θ`; `nothing` (default)
  for the price alone. More terms than the price needs, and an `ArgumentError` where the derivatives of the series
  decay too slowly (Variance Gamma at a short maturity).
- `N_max` (keyword): the largest number of terms the tolerance may ask for; more throws an `ArgumentError`.
- `mode` (keyword): the execution mode, `FinancialMonteCarlo.SerialMode()` (default) or `FinancialMonteCarlo.CudaMode()` with CUDA.jl loaded; `FinancialMonteCarlo.with_mode(method, mode)` changes it.
"""
struct CosMethod{G <: Union{CosTerms, CosPlannedTerms, CosTolerance}, modeType <: FinancialMonteCarlo.AbstractMode} <: FinancialFFT.AbstractIntegralMethod
    grid::G
    mode::modeType
    function CosMethod(grid::G, mode::modeType) where {G <: Union{CosTerms, CosPlannedTerms, CosTolerance}, modeType <: FinancialMonteCarlo.AbstractMode}
        return new{G, modeType}(grid, mode)
    end
end
CosMethod(N::Integer, mode::FinancialMonteCarlo.AbstractMode) = CosMethod(CosTerms(N), mode)
CosMethod(N::Integer; tail::Union{Nothing, Real} = nothing, mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = CosMethod(CosTerms(N, tail), mode)
CosMethod(ε::AbstractFloat; gradient_tolerance::Union{Nothing, Real} = nothing, N_max::Integer = 2^20, mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = CosMethod(CosTolerance(ε, N_max, gradient_tolerance), mode)
export CosMethod
# The expansion is on the put, whose payoff is bounded. The coefficients of a call grow like exp(b): they lose accuracy
# to rounding when the range is wide, and the heavy right tail they need is beyond it when it is not. Parity needs neither.
#
# Every strike has a range of its own at the cost of a shared one (#155, D-023). For y = log(S_T / K_j) it is the range
# [a, b] of log(S_T / S0) moved by log(S0 / K_j): a_j = a + log(S0 / K_j), the same width W for every strike. So the
# frequencies u_k = k π / W are shared, and the cosine coefficients of the density of y too,
#   g_k = (2 / W) Re[φ(u_k) exp(i u_k (drift - a))]   (halved for k = 0: g_0 = 1 / W),
# since the distance of the density from the start of its range does not depend on the strike. Only the payoff does,
# through the length l_j = min(max(-a_j, 0), W) of the part of the range where the put pays and its end h_j = min(b_j, 0):
#   ∫ (1 - e^y) cos(u (y - a_j)) dy = [e^(h_j - l_j) - e^h_j (cos(u l_j) - sin(u l_j) / u)] / (1 + u²)   for k >= 1
# (sin(u l_j) = 0 where h_j < 0: there l_j = W). With C_k = -g_k (1 + i / u_k) / (1 + u_k²) and C_0 = -g_0 the price is
#   P_j / (K_j e^{-rT}) = l_j / W + e^h_j S_j - e^(h_j - l_j) Σ_k Re C_k,   S_j = Re Σ_k C_k exp(i k θ_j),  θ_j = π l_j / W:
# one series per strike with shared coefficients, a Clenshaw sum, and one sum for the smile. One formula covers a strike
# inside its range, one below it (l_j = 0: the price is 0) and one above it (l_j = W), continuously.
# A binary put has ∫ cos(u (y - a_j)) dy = sin(u l_j) / u: l_j / W + S_j with C_k = -i g_k / u_k and C_0 = 0.

# The length l_j and the end h_j of the part of the range [a_j, a_j + W] of a strike where the put pays.
cos_payoff_length(a_j, W) = larger(smaller(-a_j, W), zero(W))
cos_payoff_end(a_j, W) = smaller(a_j + W, zero(W))
# min and max through <: those of dual numbers go through isless, which reads the bits of a float as an integer, and Enzyme
# over ForwardDiff then fails to compile on Julia 1.10 (IllegalTypeAnalysisException). A NaN in x stays.
smaller(x, y) = ifelse(y < x, y, x)
larger(x, y) = ifelse(y > x, y, x)

# g_k W for the exponent ψ_re + i ψ_im at u, x the distance of the drift from the start of the range; first flags k = 0.
@muladd cos_density_coefficient(ψ_re, ψ_im, u, x, first) = (1 + !first) * (exp_or_zero(ψ_re) * cos(u * x + ψ_im))
# C_k from g_k: its real part (the weight of -cos(u l) in the payoff) and its imaginary part (that of sin(u l)).
cos_series_re(::VanillaPayoff, g, u) = @. @muladd(-g / (1 + u * u))
cos_series_re(::BinaryPayoff, g, _) = zero(g)
cos_series_im(::VanillaPayoff, _, c_re, u, first) = @. c_re / (first + u)
cos_series_im(::BinaryPayoff, g, _, u, first) = @. -g / (first + u)

# The put per unit of discounted strike, from the exponent at the frequencies: x is the distance of the drift from the start
# of the range, a_K the start of the range of each strike (a number or a vector). On the CPU the Clenshaw recurrence costs
# a sincos per strike instead of one per term and strike.
function cos_put(opt, ψ, u, x, a_K, W, du, ::FinancialMonteCarlo.SerialMode)
    first = cos_first_term_flags(length(u))
    g = cos_density_coefficient.(FinancialFFT.real.(ψ), FinancialFFT.imag.(ψ), u, x, first) ./ W
    c_re = cos_series_re(opt, g, u)
    c_im = cos_series_im(opt, g, c_re, u, first)
    l = cos_payoff_length.(a_K, W)
    c_re_sum, c_im_sum = clenshaw_trim(c_re, c_im)
    # the strikes four at a time (#118)
    S = cos_clenshaw_sums(c_re_sum, c_im_sum, l .* du)
    return cos_put_sum(opt, S, c_re, l, cos_payoff_end.(a_K, W), W)
end
# Re Σ_k (c_re_k + i c_im_k) exp(i k θ): one option (θ a number) by itself, a smile through clenshaw_exp_sums (#118).
cos_clenshaw_sums(c_re, c_im, θ::Number) = clenshaw_exp_sum(c_re, c_im, θ, Val(true))
cos_clenshaw_sums(c_re, c_im, θ) = clenshaw_exp_sums(c_re, c_im, θ, nothing)
cos_put_sum(::VanillaPayoff, S, c_re, l, h, W) = (C = sum(c_re); @. @muladd(l / W + exp_or_zero(h) * S - exp_or_zero(h - l) * C))
cos_put_sum(::BinaryPayoff, S, _, l, _, W) = @. l / W + S

# Other modes (GPU) cannot index the coefficients. There every array operation costs a kernel, 10-30 μs whatever it
# computes, a number brought back to the host as much again, and on a smile the cost of a term counts too (terms × strikes).
cos_put(opt, ψ, u, x, a_K, W, _, ::FinancialMonteCarlo.AbstractMode) = cos_put_device(cos_payoff_kind(opt), ψ, u, x, a_K, W)
cos_payoff_kind(::VanillaPayoff) = Val(:vanilla)
cos_payoff_kind(::BinaryPayoff) = Val(:binary)
# The first term, k = 0, in closed form: 1 / W times the integral of the payoff over the range. The sums start at k = 1
# (cos_term_indices), so no kernel divides by u_0 = 0: a guard on u, whatever its form, gave a wrong or a NaN derivative
# with one of the back-ends.
cos_first_term(::Val{:vanilla}, l, h, W) = (l + exp_or_zero(h - l) - exp_or_zero(h)) / W
cos_first_term(::Val{:binary}, l, _, W) = l / W
# g_k, over 1 + u_k² for a vanilla
cos_term_coefficient(::Val{:vanilla}, ψ, u, x, W) = cos_density_coefficient(FinancialFFT.real(ψ), FinancialFFT.imag(ψ), u, x, false) / (W * @muladd(1 + u * u))
cos_term_coefficient(::Val{:binary}, ψ, u, x, W) = cos_density_coefficient(FinancialFFT.real(ψ), FinancialFFT.imag(ψ), u, x, false) / W
# One option: one reduction over the terms, each the density coefficient times the integral of the payoff.
function cos_put_device(kind, ψ, u, x, a_K::Number, W)
    l, h = cos_payoff_length(a_K, W), cos_payoff_end(a_K, W)
    return cos_first_term(kind, l, h, W) + cos_payoff_sum(kind, cos_term_coefficient.(Ref(kind), ψ, u, x, W), u, l, h)
end
# A smile: S_j with one cos per term and strike, C_k = r_k exp(i p_k), whose modulus and phase have closed forms (no hypot
# nor atan of two coefficients that underflow to zero together, where they have no derivative). Vanilla: C_k = Re C_k (1 + i / u_k);
# binary: C_k = i Im C_k and cos(u l + π / 2) = -sin(u l).
function cos_put_device(kind, ψ, u, x, a_K, W)
    r = cos_modulus.(Ref(kind), ψ, u, x, W)
    p = cos_phase.(Ref(kind), u)
    l = cos_payoff_length.(a_K, W)
    return cos_put_sums(kind, phased_cos_sum(r, p, u, l), r, p, l, a_K, W)
end
cos_modulus(kind::Val{:vanilla}, ψ, u, x, W) = -cos_term_coefficient(kind, ψ, u, x, W) * sqrt(@muladd(1 + u * u)) / u
cos_modulus(kind::Val{:binary}, ψ, u, x, W) = -cos_term_coefficient(kind, ψ, u, x, W) / u
cos_phase(::Val{:vanilla}, u) = atan(inv(u))
cos_phase(::Val{:binary}, u) = oftype(u, pi) / 2
cos_put_sums(::Val{:vanilla}, S, r, p, l, a_K, W) = cos_vanilla_sums.(S, cos_total(r, p), l, a_K, W)
cos_put_sums(::Val{:binary}, S, _, _, l, _, W) = @. l / W + S
cos_vanilla_sums(S, C, l, a_K, W) = (h = cos_payoff_end(a_K, W); @muladd(cos_first_term(Val(:vanilla), l, h, W) + exp_or_zero(h) * S - exp_or_zero(h - l) * C))

# The range [a, b] of log(S_T / S0) and the number of terms N of a CosMethod, for this model and payoff:
# cos_range_and_terms(method.grid, model, und, zero_rate, payoff). N, the tail probability of the range and the optima of
# its Chernoff bound are constants for differentiation (cos_bound_and_terms, on the values); the range is the bound at
# those optima, with its derivatives (#64, D-016). With a constant range the derivatives were those of a series whose
# range does not follow the parameters: once it has not converged, they are not the derivatives of the price
# (FinancialCalibrator.jl#66: a Heston calibration with CosMethod(128) stopped, its gradient 9% off near the optimum).
function cos_range_and_terms(grid, model, und, zero_rate, opt)
    s_minus, s_plus, log_tail, N = cos_bound_and_terms(grid, model, und, zero_rate, opt)
    T = opt.T
    drift = FinancialMonteCarlo.integral(zero_rate.r, T) - FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T)
    a, b = chernoff_range(model, T, drift, log_tail, s_minus, s_plus)
    return a, b, N
end
# The constants of the fixed form: the optima of the range at its tail (1e-14 by default, the range of
# compute_chernorff_limits), N as given.
function cos_bound_and_terms(grid::Union{CosTerms, CosPlannedTerms}, model, und, zero_rate, opt)
    T = v_value_mod(opt.T)
    rT = v_value_mod(FinancialMonteCarlo.integral(zero_rate.r, T))
    dT = v_value_mod(FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T))
    FT = float_type(rT - dT, T)
    log_tail = cos_log_tail(grid.tail, FT)
    s_minus, s_plus = cos_optima(grid, model, T, log_tail, one(FT), sqrt(eps(FT)))
    return s_minus, s_plus, ignore_derivatives_mod(log_tail), grid.N
end
cos_optima(::CosTerms, model, T, log_tail, s_min, toll) = chernoff_optima(model, T, log_tail, s_min, toll)
cos_optima(grid::CosPlannedTerms, model, T, log_tail, s_min, toll) = chernoff_optimum_constant(model, T, log_tail, s_min, toll, -1, grid.lower), chernoff_optimum_constant(model, T, log_tail, s_min, toll, 1, grid.upper)
# The log of the tail probability of the fixed form: that of compute_chernorff_limits by default, or the one given.
cos_log_tail(::Nothing, FT) = log(scaled_tolerance(FT, 1e-14))
cos_log_tail(tail, FT) = log(to_float_type(FT, tail))

# Envelope of the cosine coefficients of the put of a strike whose range pays on [a, h] = [h_j - l_j, h_j], per unit of
# strike (k >= 1, the factor 2 included), at the frequency u:
# - vanilla: 2 [e^a - e^h (cos(uL) - sin(uL) / u)] / (1 + u²), below 2 [e^a + e^h √(1 + 1/u²)] / (1 + u²): decays like 1/u²;
# - binary: 2 sin(uL) / u, below 2 min(L, 1/u), L = h - a.
# Times the strike K it grows with K (K e^a_j = S0 e^a for every strike, K e^h_j = min(K, S0 e^b)), and so does the binary
# one: the envelope at the largest strike covers the smile.
struct CosPayoffEnvelope{V, FT}
    a::FT
    h::FT
end
cos_payoff_envelope(::VanillaPayoff, a, h) = CosPayoffEnvelope{VanillaPayoff, typeof(a)}(a, h)
cos_payoff_envelope(::BinaryPayoff, a, h) = CosPayoffEnvelope{BinaryPayoff, typeof(a)}(a, h)
(e::CosPayoffEnvelope{VanillaPayoff})(u) = 2 * @muladd(exp(e.h) * sqrt(1 + inv(u * u)) + exp(e.a)) / @muladd(1 + u * u)
(e::CosPayoffEnvelope{BinaryPayoff})(u) = 2 * min(e.h - e.a, inv(u))

# CosMethod(ε): the price is P Σ_k c_k cos(…) with P = K e^{-rT} (vanilla) or e^{-rT} (binary) and |c_k| below
# envelope(u_k) |φ(u_k)| / (b - a), u_k = k π / (b - a), so that Σ_{k > N} ≈ (1/π) ∫_{u_N}^∞ envelope |φ| du, the
# integral of the Lewis and Carr-Madan bounds (frequency_error_terms, fft_parameters.jl). Two errors, ε / 2 each:
# - the range: the series with φ, the transform of the whole density, prices exactly the even 2(b - a)-periodic
#   extension of the put (its coefficients are absolutely summable), and both lie in [0, P]; so the two classical range
#   errors together are at most P (P(X < a) + P(X > b)), for any law (#138; a binary also up to an atom at the strike).
#   A tail probability ε / (4P) per side gives ε / 2. The range follows the parameters (D-016), so the derivatives need no
#   smaller tail: its part of their error is below 1e-3 ε (#148, D-022).
# - the series: the smallest u* whose tail integral is below ε / 2, and N = ceil(u* (b - a) / π).
# With a gradient tolerance ε_g, the terms of the relative derivatives θ ∂/∂θ get ε_g / 2 in the same way: the derivative
# brings down i u from the phase (the spot, the ends of the range) and θ ∂ψ/∂θ from the characteristic function, of the
# size of 2 |ψ| (exact for σ in Black Scholes), so a term is weighted by u + 2 |ψ(u)|.
# The range of log(S_T / S0) for a tail probability, its width, and the envelope of the payoff coefficients on the range of
# the largest strike.
function cos_range_and_envelope(model, T, log_tail, drift, S0, K_max, opt)
    FT = typeof(log_tail)
    optima = chernoff_optima(model, T, log_tail, one(FT), sqrt(eps(FT)))
    lims = chernoff_range(model, T, drift, log_tail, optima...)
    W = lims[2] - lims[1]
    a = lims[1] + log(S0 / K_max)
    h = cos_payoff_end(a, W)
    return optima, W, cos_payoff_envelope(opt, h - cos_payoff_length(a, W), h)
end
# |term| of the series at the frequency u, up to 1 / (b - a): a callable, not a closure over a reassigned envelope (a
# boxed variable makes the pricer not inferred). gradient_weight: ε / ε_g for a gradient tolerance ε_g, so that one sum
# compared with ε / 2 covers the price and the derivatives, or nothing for the price alone.
struct CosTermModulus{E, M, TT, W}
    envelope::E
    model::M
    T::TT
    gradient_weight::W
end
function (m::CosTermModulus)(u)
    ψ = FinancialFFT.characteristic_exponent_i(u * im, m.model, m.T)
    return m.envelope(u) * v_value_mod(exp_or_zero(real(ψ))) * cos_derivative_factor(m.gradient_weight, u, ψ)
end
cos_derivative_factor(::Nothing, u, ψ) = one(u)
cos_derivative_factor(weight, u, ψ) = max(one(u), weight * @muladd(u + 2 * hypot(v_value_mod(real(ψ)), v_value_mod(imag(ψ)))))
cos_gradient_weight(::Nothing, ε) = nothing
cos_gradient_weight(gradient_tolerance, ε) = ε / to_float_type(typeof(ε), gradient_tolerance)
# The smaller of the two tolerances, for the range.
cos_range_tolerance(::Nothing, ε) = ε
cos_range_tolerance(gradient_tolerance, ε) = min(ε, to_float_type(typeof(ε), gradient_tolerance))

function cos_bound_and_terms(grid::CosTolerance, model, und, zero_rate, opt)
    optima, tail, N = cos_tolerance_choice(grid, model, und, zero_rate, opt)
    return optima..., log(tail), N
end
# The choice of CosMethod(ε): the optima of the range, its tail probability and N.
function cos_tolerance_choice(grid::CosTolerance, model, und, zero_rate, opt)
    FT, T, S0, rT, dT, _, K_max, _, ε = fft_error_setup(model, und, zero_rate, opt, grid.ε)
    P = opt isa BinaryPayoff ? exp(-rT) : K_max * exp(-rT)
    drift = rT - dT
    # a constant: a dual tail reaches the bracketing of the Chernoff optimum (ForwardDiff, large strikes). Never above 1e-4:
    # a tolerance near the price itself would leave no range.
    tail = ignore_derivatives_mod(min(cos_range_tolerance(grid.gradient_tolerance, ε) / (4 * P), to_float_type(FT, 1e-4)))
    optima, bma, envelope = cos_range_and_envelope(model, T, log(tail), drift, S0, K_max, opt)
    modulus = CosTermModulus(envelope, model, T, cos_gradient_weight(grid.gradient_tolerance, ε))
    u_star = ignore_derivatives_mod(truncation_frequency_bound(modulus, P, ε / 2, ε))
    # compared before the conversion: at extreme parameters (a trial point of a calibration) it does not fit an Int
    terms = ceil(u_star * bma * invπ)
    terms <= grid.N_max || throw(ArgumentError("a tolerance of $(grid.ε) needs $terms terms, more than N_max = $(grid.N_max)"))
    N = max(8, Int(terms))
    return optima, tail, N
end

"""
    FinancialFFT.cos_fixed_method(method::CosMethod, model, und, zero_rate, payoff)

The `CosMethod(N; tail)` that prices `payoff` as `method` does at these parameters: `method` itself for a fixed
`CosMethod(N; tail)`; for `CosMethod(ε)`, the terms and the tail it chooses there, so that the same prices follow
without choosing them again at every pricing (FinancialCalibrator.jl#55 chooses them once per maturity).
"""
cos_fixed_method(method::CosMethod{<:CosTerms}, model, und, zero_rate, opt) = method
function cos_fixed_method(method::CosMethod{<:CosTolerance}, model, und, zero_rate, opt)
    _, tail, N = cos_tolerance_choice(method.grid, model, und, zero_rate, opt)
    return CosMethod(N; tail = tail, mode = method.mode)
end

# The constants of the COS pricer, each in a function marked @non_differentiable and called without a closure: a
# ChainRulesCore.@ignore_derivatives block costs Zygote ~2.4 μs (0.7.20) for the closure it traces (#98). ForwardDiff,
# ReverseDiff, Mooncake and Enzyme do not read the mark: the values come through v_value_mod and ignore_derivatives_mod.
# The range, the frequencies and the coefficients follow the parameters (#64, D-016); N, the optima of the
# Chernoff bound, the term indices and the flag of the halved first term do not.
ChainRulesCore.@non_differentiable cos_bound_and_terms(::Any, ::Any, ::Any, ::Any, ::Any)
ChainRulesCore.@non_differentiable cos_fixed_method(::Any, ::Any, ::Any, ::Any, ::Any)
# The indices k = 0, …, N of the terms, on the device of the mode: integers, so that the frequencies k π / (b - a) are a
# vector, not a float range (Enzyme has no derivative for the TwicePrecision of Base.floatrange, EnzymeAD/Enzyme.jl#4016,
# FinancialCalibrator.jl#41), each rounded once. Outside SerialMode k = 1, …, N: cos_first_term is the term k = 0.
cos_term_indices(N, ::FinancialMonteCarlo.SerialMode) = collect(0:N)
cos_term_indices(N, mode) = FinancialFFT.adapt_array(collect(1:N), mode)
ChainRulesCore.@non_differentiable cos_term_indices(::Any, ::Any)
# The frequencies k π / (b - a) of those indices, from du = π / (b - a).
cos_frequencies(du, N, mode) = cos_term_indices(N, mode) .* du
# The flag of the first term, k = 0.
cos_first_term_flags(n) = PatternVector(n, InitialValuePattern(true, false))
ChainRulesCore.@non_differentiable cos_first_term_flags(::Any)

function pricer(mcProcess::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, r::FinancialMonteCarlo.AbstractZeroRateCurve, method::CosMethod, opt_::FourierPayoff)
    mode = FinancialMonteCarlo.execution_mode(method)
    opt = FinancialMonteCarlo.to_mode(opt_, mode)
    T = opt.T
    S0 = und.S0
    dT = FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T)
    rT = FinancialMonteCarlo.integral(r.r, T)
    K = opt.K
    # The range [a, b] of log(S_T / S0), which every strike moves by log(S0 / K): its width, the frequencies and the
    # coefficients of the density are shared (#155). It keeps its derivatives (#64); its constants come from functions
    # marked @non_differentiable (#98).
    a, b, N = cos_range_and_terms(method.grid, mcProcess, und, r, opt)
    W = b - a
    du = pi / W
    u = cos_frequencies(du, N, mode)
    drift = rT - dT - FinancialFFT.characteristic_exponent_i(1, mcProcess, T)
    v_char_exp = @. FinancialFFT.characteristic_exponent_i(u * im, mcProcess, T)
    a_K = @. a + log(S0 / K)
    df = exp(-rT)
    put_price = adjust_price_adimensional(cos_put(opt, v_char_exp, u, drift - a, a_K, W, du, mode), opt) .* df
    return put_to_option(put_price, S0 * exp(-dT), df, opt)
end
