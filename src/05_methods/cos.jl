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
struct CosTolerance{num <: Real, num_1 <: Integer}
    ε::num
    N_max::num_1
    function CosTolerance(ε::num, N_max::num_1) where {num <: Real, num_1 <: Integer}
        check_quadrature_tolerance(ε, N_max)
        return new{num, num_1}(ε, N_max)
    end
end

"""
    CosMethod(N; tail = nothing, mode = SerialMode())
    CosMethod(ε; N_max = 2^20, mode = SerialMode())

Fourier-cosine expansion method of Fang & Oosterlee (2008). The density of the log-price is expanded on
a truncation interval `[a, b]` with the cosine terms `k = 0, …, N`; the interval is computed from a
Chernoff bound on the tails of the process (see [Truncation range](@ref)), so no range parameter is needed.
The expansion is on the put, and calls follow from parity: a call needs no information on the right tail of the process.

With a tolerance `ε` (a float), the number of terms (and, for a very small `ε`, the tail probability of the range) is
chosen at pricing time, for the model, the maturity and the strikes, so that the price error stays below `ε`; both
come from the characteristic function `φ`:
- the range: the mass outside it, weighted by the cosine coefficients of the put, gets `ε / 2`; the tail probability
  is never above the `1e-14` of the fixed form, which the derivatives need (see [Truncation range](@ref)).
- `N` (series truncation): the terms beyond `N` are below `|φ(u_k)|` times an envelope of the cosine coefficients of
  the put (decaying like `1 / u²`, like `1 / u` for a binary), at the frequencies `u_k = k π / (b - a)`. Their sum is
  estimated by the integral of this product beyond `u_N` (at the parameters of the model, an estimate rather than a
  rigorous bound) and gets `ε / 2`. A wide range (heavy tails, such as Kou with rare up jumps) or a slowly decaying `φ`
  (a short maturity, a small variance) asks for more terms.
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
- `N_max` (keyword): the largest number of terms the tolerance may ask for; more throws an `ArgumentError`.
- `mode` (keyword): the execution mode, `FinancialMonteCarlo.SerialMode()` (default) or `FinancialMonteCarlo.CudaMode()` with CUDA.jl loaded; `FinancialMonteCarlo.with_mode(method, mode)` changes it.
"""
struct CosMethod{G <: Union{CosTerms, CosTolerance}, modeType <: FinancialMonteCarlo.AbstractMode} <: FinancialFFT.AbstractIntegralMethod
    grid::G
    mode::modeType
    function CosMethod(grid::G, mode::modeType) where {G <: Union{CosTerms, CosTolerance}, modeType <: FinancialMonteCarlo.AbstractMode}
        return new{G, modeType}(grid, mode)
    end
end
CosMethod(N::Integer, mode::FinancialMonteCarlo.AbstractMode) = CosMethod(CosTerms(N), mode)
CosMethod(N::Integer; tail::Union{Nothing, Real} = nothing, mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = CosMethod(CosTerms(N, tail), mode)
CosMethod(ε::AbstractFloat; N_max::Integer = 2^20, mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = CosMethod(CosTolerance(ε, N_max), mode)
export CosMethod
# The expansion is on the put, whose payoff is bounded. The coefficients of a call grow like exp(b): they lose accuracy
# to rounding when the range is wide, and the heavy right tail they need is beyond it when it is not. Parity needs neither.
# Payoff of the put against cos(u (y - a)) for y = log(S_T / K) in [a, h], with k = 0 halved: adj flags that term.
@muladd function cos_binary_put_integral(u, adj, a, h)
    return (1 + !adj) * (adj * (h - a) + sin(u * (h - a)) / (adj + u))
end

function cos_put_integral(u, adj, a, h)
    sin_u, cos_u = sincos(u * (h - a))
    return cos_binary_put_integral(u, adj, a, h) - (1 + !adj) * (exp(h) * (cos_u + u * sin_u) - exp(a)) / (1 + u^2)
end

cos_payoff_integral(::VanillaPayoff) = cos_put_integral
cos_payoff_integral(::BinaryPayoff) = cos_binary_put_integral

# Σ_k coefficient_k cos(u_k x + phase_k) for each x (a number or a vector, one per strike).
# On the CPU it is the real part of Σ_k C_k exp(i k θ), with C_k = coefficient_k exp(i phase_k) and θ = π x / (b - a): the
# Clenshaw recurrence costs a sincos per strike instead of a cos per term and strike, and the phases (which
# do not depend on the strike) are folded into C_k once. Other modes (GPU) cannot index the coefficients, and keep one cos per term.
function cos_phased_series(coefficient, phase, u, x, ::FinancialMonteCarlo.SerialMode)
    sin_cos = sincos_mod.(phase)
    c_re = @. coefficient * last(sin_cos)
    c_im = @. coefficient * first(sin_cos)
    c_re_sum, c_im_sum = clenshaw_trim(c_re, c_im)
    θ = x .* (last(u) / (length(u) - 1))
    # the strikes four at a time (#118)
    return cos_clenshaw_sums(c_re_sum, c_im_sum, θ)
end
cos_phased_series(coefficient, phase, u, x, ::FinancialMonteCarlo.AbstractMode) = phased_cos_sum(coefficient, phase, u, x)
# Re Σ_k (c_re_k + i c_im_k) exp(i k θ): one option (θ a number) by itself, a smile through clenshaw_exp_sums (#118).
cos_clenshaw_sums(c_re, c_im, θ::Number) = clenshaw_exp_sum(c_re, c_im, θ, Val(true))
cos_clenshaw_sums(c_re, c_im, θ) = clenshaw_exp_sums(c_re, c_im, θ, nothing)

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
function cos_bound_and_terms(grid::CosTerms, model, und, zero_rate, opt)
    T = v_value_mod(opt.T)
    rT = v_value_mod(FinancialMonteCarlo.integral(zero_rate.r, T))
    dT = v_value_mod(FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T))
    FT = float_type(rT - dT, T)
    log_tail = cos_log_tail(grid.tail, FT)
    s_minus, s_plus = chernoff_optima(model, T, log_tail, one(FT), sqrt(eps(FT)))
    return s_minus, s_plus, ignore_derivatives_mod(log_tail), grid.N
end
# The log of the tail probability of the fixed form: that of compute_chernorff_limits by default, or the one given.
cos_log_tail(::Nothing, FT) = log(scaled_tolerance(FT, 1e-14))
cos_log_tail(tail, FT) = log(to_float_type(FT, tail))

# Envelope of the cosine coefficients of the put on y = log(S_T / K) in [a, h] (cos_put_integral, cos_binary_put_integral,
# k >= 1, the factor 2 included), at the frequency u, with L = h - a:
# - vanilla: 2 [sin(uL) (1/u - e^h u / (1 + u²)) - (e^h cos(uL) - e^a) / (1 + u²)], below
#   2 [min(1, uL) |1/u - e^h u / (1 + u²)| + (e^h + e^a) / (1 + u²)], decaying like 1/u²;
# - binary: 2 sin(uL) / u, below 2 min(L, 1/u).
struct CosPayoffEnvelope{V, FT}
    a::FT
    h::FT
end
cos_payoff_envelope(::VanillaPayoff, a, h) = CosPayoffEnvelope{VanillaPayoff, typeof(a)}(a, h)
cos_payoff_envelope(::BinaryPayoff, a, h) = CosPayoffEnvelope{BinaryPayoff, typeof(a)}(a, h)
(e::CosPayoffEnvelope{VanillaPayoff})(u) = 2 * (min(one(u), u * (e.h - e.a)) * abs(inv(u) - exp(e.h) * u / (1 + u^2)) + (exp(e.h) + exp(e.a)) / (1 + u^2))
(e::CosPayoffEnvelope{BinaryPayoff})(u) = 2 * min(e.h - e.a, inv(u))

# Supremum of exp(-c n) (α + β n) over real n ≥ 0. The continuous supremum
# bounds the integer cell indices, and its only candidates are n = 0 and the stationary point.
function cos_affine_exponential_sup(c, α, β)
    c > zero(c) || return iszero(β) ? α : Inf * one(c)
    iszero(β) && return α
    n_star = inv(c) - α / β
    n_star <= zero(n_star) && return α
    isfinite(n_star) || return oftype(α + β, Inf)
    return max(α, exp(-c * n_star) * (α + β * n_star))
end

# A payoff-weighted endpoint derivative over one full periodic tail, for the put
# folding map q(x) = a + (b-a) F((x-a)/(b-a)). The first cell is evaluated
# exactly. Later cells use |∂q| ≤ α + βn and the closed-form envelope above.
function cos_put_folding_supremum(a, b, da, db, s, ::Val{:right})
    a >= zero(a) && return zero(a + b + da + db + s)
    s > zero(s) || throw(DomainError(s, "right-tail Chernoff exponent must be positive"))
    D = b - a
    C = abs(da) + abs(db)
    c = 2 * s * D
    first_cell = b <= zero(b) ? 2 * abs(db) * exp(b) : 2 * abs(db) * exp(-s * b)
    # Even cells m=2n start at a distance (2n-1)D and have |∂q| ≤ 2nC;
    # odd cells m=2n+1 start at 2nD and have |∂q| ≤ 2|db|+2nC.
    even_cells = exp(-s * D) * cos_affine_exponential_sup(c, 2 * C, 2 * C)
    odd_cells = exp(-2 * s * D) * cos_affine_exponential_sup(c, 2 * abs(db) + 2 * C, 2 * C)
    return max(first_cell, even_cells, odd_cells)
end

function cos_put_folding_supremum(a, b, da, db, s, ::Val{:left})
    a >= zero(a) && return zero(a + b + da + db + s)
    s < zero(s) || throw(DomainError(s, "left-tail Chernoff exponent must be negative"))
    D = b - a
    C = abs(da) + abs(db)
    p = abs(s)
    c = 2 * p * D
    first_cell = b <= zero(b) ? 2 * abs(da) * exp(max(a, b - p * D)) : 2 * abs(da) * exp(min(one(p), p) * a)
    # Cells m=-2n start (2n-1)D from a with |∂q| ≤ 2nC; cells m=-(2n+1)
    # start 2nD from a with |∂q| ≤ 2|da|+2nC.
    even_cells = exp(-p * D) * cos_affine_exponential_sup(c, 2 * C, 2 * C)
    odd_cells = exp(-2 * p * D) * cos_affine_exponential_sup(c, 2 * abs(da) + 2 * C, 2 * C)
    return max(first_cell, even_cells, odd_cells)
end

# Since exp(-s t(s)) M(s) = tail at a Chernoff endpoint, the endpoint
# derivatives supplied by the caller give this moving-boundary bound directly.
# `s_minus` is signed and negative (the range optimizer stores its magnitude);
# `tail` may be an upper bound for an interior strike of a shared smile range.
function cos_moving_boundary_bound(a, b, da, db, s_minus, s_plus, tail, scale)
    a < b || throw(ArgumentError("COS interval must satisfy a < b"))
    zero(tail) < tail <= one(tail) || throw(DomainError(tail, "tail must be in (0, 1]"))
    scale >= zero(scale) || throw(DomainError(scale, "price scale must be nonnegative"))
    K_minus = cos_put_folding_supremum(a, b, da, db, s_minus, Val(:left))
    K_plus = cos_put_folding_supremum(a, b, da, db, s_plus, Val(:right))
    return scale * tail * (K_minus + K_plus)
end

# CosMethod(ε): the price is P Σ_k c_k cos(…) with P = K e^{-rT} (vanilla) or e^{-rT} (binary) and |c_k| below
# envelope(u_k) |φ(u_k)| / (b - a), u_k = k π / (b - a), so that Σ_{k > N} ≈ (1/π) ∫_{u_N}^∞ envelope |φ| du, the
# integral of the Lewis and Carr-Madan bounds (frequency_error_terms, fft_parameters.jl). Two errors, ε / 2 each:
# - the range: the series with φ, the transform of the whole density, prices exactly the even 2(b - a)-periodic
#   extension of the put (its coefficients are absolutely summable), and both lie in [0, P]; so the two classical range
#   errors together are at most P (P(X < a) + P(X > b)), for any law (#138; a binary also up to an atom at the strike).
#   A tail probability ε / (4P) per side gives ε / 2; never above the 1e-14 of the fixed form.
# - the series: the smallest u* whose tail integral is below ε / 2, and N = ceil(u* (b - a) / π).
# The range of log(S_T / S0) for a tail probability, its union on y = log(S_T / K) over the strikes, and the envelope of
# the payoff coefficients on it.
function cos_range_on_strikes(model, T, log_tail, drift, S0, K_min, K_max, opt)
    FT = typeof(log_tail)
    optima = chernoff_optima(model, T, log_tail, one(FT), sqrt(eps(FT)))
    lims = chernoff_range(model, T, drift, log_tail, optima...)
    a, b = lims[1] + log(S0 / K_max), lims[2] + log(S0 / K_min)
    return optima, b - a, cos_payoff_envelope(opt, a, max(a, min(zero(FT), b)))
end
# |term| of the series at the frequency u, up to 1 / (b - a): a callable, not a closure over a reassigned envelope (a
# boxed variable makes the pricer not inferred)
struct CosTermModulus{E, M, TT}
    envelope::E
    model::M
    T::TT
end
(m::CosTermModulus)(u) = m.envelope(u) * v_value_mod(exp_or_zero(real(FinancialFFT.characteristic_exponent_i(u * im, m.model, m.T))))

function cos_bound_and_terms(grid::CosTolerance, model, und, zero_rate, opt)
    optima, log_tail, N, _ = cos_tolerance_choice(grid, model, und, zero_rate, opt)
    return optima..., log_tail, N
end
# The choice of CosMethod(ε): the optima of the range, the log of its tail, N, and the tail itself where ε asks for one
# below the 1e-14 of the fixed form (nothing otherwise).
function cos_tolerance_choice(grid::CosTolerance, model, und, zero_rate, opt)
    FT, T, S0, rT, dT, K_min, K_max, _, ε = fft_error_setup(model, und, zero_rate, opt, grid.ε)
    P = opt isa BinaryPayoff ? exp(-rT) : K_max * exp(-rT)
    drift = rT - dT
    # a constant, as the floor: a dual tail reaches the bracketing of the Chernoff optimum (ForwardDiff, large strikes).
    # The tail no longer depends on the range, so the range is computed once, at the tail it uses (#138).
    tail = ignore_derivatives_mod(ε / (4 * P))
    floor_log_tail = log(scaled_tolerance(FT, 1e-14))
    below_floor = log(tail) < floor_log_tail
    log_tail = below_floor ? log(tail) : floor_log_tail
    optima, bma, envelope = cos_range_on_strikes(model, T, log_tail, drift, S0, K_min, K_max, opt)
    u_star = ignore_derivatives_mod(truncation_frequency_bound(CosTermModulus(envelope, model, T), P, ε / 2, ε))
    N = max(8, ceil(Int, u_star * bma * invπ))
    N > grid.N_max && throw(ArgumentError("a tolerance of $(grid.ε) needs $N terms, more than N_max = $(grid.N_max)"))
    return optima, ignore_derivatives_mod(log_tail), N, below_floor ? tail : nothing
end

"""
    FinancialFFT.cos_fixed_method(method::CosMethod, model, und, zero_rate, payoff)

The `CosMethod(N; tail)` that prices `payoff` as `method` does at these parameters: `method` itself for a fixed
`CosMethod(N; tail)`; for `CosMethod(ε)`, the terms and the tail it chooses there, so that the same prices follow
without choosing them again at every pricing (FinancialCalibrator.jl#55 chooses them once per maturity).
"""
cos_fixed_method(method::CosMethod{<:CosTerms}, model, und, zero_rate, opt) = method
function cos_fixed_method(method::CosMethod{<:CosTolerance}, model, und, zero_rate, opt)
    _, _, N, tail = cos_tolerance_choice(method.grid, model, und, zero_rate, opt)
    return CosMethod(N; tail = tail, mode = method.mode)
end

# The constants of the COS pricer, each in a function marked @non_differentiable and called without a closure: a
# ChainRulesCore.@ignore_derivatives block costs Zygote ~2.4 μs (0.7.20) for the closure it traces (#98). ForwardDiff,
# ReverseDiff, Mooncake and Enzyme do not read the mark: the values come through v_value_mod and ignore_derivatives_mod.
# The range, the frequencies and the payoff coefficients follow the parameters (#64, D-016); N, the optima of the
# Chernoff bound, the extreme strikes, the term indices and the flag of the halved first term do not.
ChainRulesCore.@non_differentiable cos_bound_and_terms(::Any, ::Any, ::Any, ::Any, ::Any)
ChainRulesCore.@non_differentiable cos_fixed_method(::Any, ::Any, ::Any, ::Any, ::Any)
# The extreme strikes of a smile (or the strike twice), constants: the range moves with S0, not with the strikes.
function cos_strike_extrema(K)
    K_min, K_max = extrema(K)
    return ignore_derivatives_mod(K_min), ignore_derivatives_mod(K_max)
end
ChainRulesCore.@non_differentiable cos_strike_extrema(::Any)
# The range of y = log(S_T / K) for every strike of a smile, from the range of log(S_T / S0).
function cos_strike_range(a_S0, b_S0, S0, K)
    K_min, K_max = cos_strike_extrema(K)
    return a_S0 + log(S0 / K_max), b_S0 + log(S0 / K_min)
end
# The indices k = 0, …, N of the terms, on the device of the mode: integers, so that the frequencies k π / (b - a) are a
# vector, not a float range (Enzyme has no derivative for the TwicePrecision of Base.floatrange, EnzymeAD/Enzyme.jl#4016,
# FinancialCalibrator.jl#41), each rounded once.
cos_term_indices(N, mode) = FinancialFFT.adapt_array(collect(0:N), mode)
ChainRulesCore.@non_differentiable cos_term_indices(::Any, ::Any)
# The frequencies k π / (b - a), k = 0, …, N, from du = π / (b - a).
cos_frequencies(du, N, mode) = cos_term_indices(N, mode) .* du
# The flag of the first term, halved, of the payoff coefficients.
cos_first_term_flags(n) = PatternVector(n, InitialValuePattern(true, false))
ChainRulesCore.@non_differentiable cos_first_term_flags(::Any)
# The cosine coefficients of the put payoff on [a, min(0, b)], the first one halved.
cos_payoff_coefficients(opt, u, a, b) = cos_payoff_integral(opt).(u, cos_first_term_flags(length(u)), a, max(a, min(0, b)))

function pricer(mcProcess::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, r::FinancialMonteCarlo.AbstractZeroRateCurve, method::CosMethod, opt_::FourierPayoff)
    mode = FinancialMonteCarlo.execution_mode(method)
    opt = FinancialMonteCarlo.to_mode(opt_, mode)
    T = opt.T
    S0 = und.S0
    dT = FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T)
    rT = FinancialMonteCarlo.integral(r.r, T)
    K = opt.K
    # The limits are for log(S_T / S0): on y = log(S_T / K) they move with the strike, and the range covers all of them.
    # Sharing it among the strikes shares the payoff coefficients: only the phase below depends on the strike.
    # The range keeps its derivatives (#64); its constants come from functions marked @non_differentiable (#98).
    a_S0, b_S0, N = cos_range_and_terms(method.grid, mcProcess, und, r, opt)
    a, b = cos_strike_range(a_S0, b_S0, S0, K)
    bma = b - a
    du = pi / bma
    u = cos_frequencies(du, N, mode)
    payoff = cos_payoff_coefficients(opt, u, a, b)
    driftT = rT - FinancialFFT.characteristic_exponent_i(1, mcProcess, T)
    v_char_exp = @. FinancialFFT.characteristic_exponent_i(u * im, mcProcess, T)
    coefficient = @. payoff * exp_or_zero(FinancialFFT.real(v_char_exp)) / bma
    phase = @. FinancialFFT.imag(v_char_exp)
    S0_adj = S0 * exp(-dT)
    x = @. log(S0_adj / K) + driftT - a
    df = exp(-rT)
    put_price = adjust_price_adimensional(cos_phased_series(coefficient, phase, u, x, mode), opt) .* df
    return put_to_option(put_price, S0_adj, df, opt)
end
