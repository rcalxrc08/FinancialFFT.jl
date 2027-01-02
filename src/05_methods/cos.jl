# The number of terms of CosMethod (and the tail probabilities of its range), given: those of a price tolerance (#48) are chosen at pricing time (fixed_size below).
const CosTail = Union{Nothing, Real, Tuple{Real, Real}}
struct CosTerms{num_1 <: Integer, num_2 <: CosTail} <: FixedSize
    N::num_1
    # the tail probability of each side of the range, those of the lower and of the upper side, or nothing for 1e-14 (scaled by the machine
    # epsilon of the type)
    tail::num_2
    function CosTerms(N::num_1, tail::num_2 = nothing) where {num_1 <: Integer, num_2 <: CosTail}
        check_nodes(N)
        check_cos_tail(tail)
        return new{num_1, num_2}(N, tail)
    end
end
# The terms and the two tails that a tolerance gives, with the optima of the range at the parameters of that choice: a TailOptimum is used as it is, by the
# price it was found for; from a KeptOptimum, that of a pricing plan, start the searches at other parameters (D-028).
struct CosPlannedTerms{num_1 <: Integer, num_2 <: Real, optimumType <: Union{TailOptimum, KeptOptimum}} <: FixedSize
    N::num_1
    tail::Tuple{num_2, num_2}
    lower::optimumType
    upper::optimumType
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
- the range: the series mirrors a path outside `[a, b]` back into it, so the path costs the difference of the two payoffs, not the
  strike. The ends are where a bound of the expected cost is `ε / 4` on each side.
- `N` (series truncation): the terms beyond `N` are below `|φ(u_k)|` times an envelope of the cosine coefficients of
  the put (decaying like `1 / u²`, like `1 / u` for a binary), at the frequencies `u_k = k π / (b - a)`. Their sum is
  estimated by the integral of this product beyond `u_N` (at the parameters of the model, an estimate rather than a
  rigorous bound) and gets `ε / 2`. A wide range (heavy tails, such as Kou with rare up jumps) or a slowly decaying `φ`
  (a short maturity, a small variance) asks for more terms.

The derivatives of the price converge more slowly than the price: each term gains a factor of about its frequency, so the
gradient of a price with an error of `ε` may err by tens of `ε`. `gradient_tolerance` sizes the series for the first
derivatives too: the error of `θ ∂V/∂θ` (a relative change of the spot, a rate or a parameter of the model, in units of
the price) stays below it. It is an estimate, like the bound on the price series, not a certificate. It changes the parameters one at
a time with `with_parameters(model, vector)`, which a model of your own has if its fields are numbers.

The choice costs about one price; for repeated pricing resolve it once with `FinancialFFT.cos_fixed_method`, which
returns the `CosMethod(N; tail)` that prices as the tolerance does at those parameters, `tail` one probability for each side. The bounds do not cover the
rounding: `ε` must stay above the floor of the formula.

The range keeps its derivatives (#64): they are those of the price as computed, so a looser `tail` (fewer terms for
the same series accuracy, at the cost of the truncated mass) still gives the derivatives of the prices it computes.

# Arguments
- `N`: number of cosine terms (`N > 2`).
- `tail` (keyword): the tail probability of each side of the truncation range, in `(0, 1)`, or a pair `(lower, upper)`; `nothing` (default) for
  `1e-14`, scaled by the machine epsilon of the float type. A looser tail narrows the range, so fewer terms reach the
  same accuracy of the series; the mass outside the range then bounds the error (about `tail` times the strike).
- `ε`: the price tolerance, an `AbstractFloat` (`ε > 0`): an integer argument is never read as a tolerance.
- `gradient_tolerance` (keyword, with `ε`): the tolerance of the relative first derivatives `θ ∂V/∂θ`; `nothing` (default)
  for the price alone. More terms than the price needs, and an `ArgumentError` where the derivatives of the series
  decay too slowly (Variance Gamma at a short maturity).
- `N_max` (keyword): the largest number of terms the tolerance may ask for; more throws an `ArgumentError`.
- `mode` (keyword): the execution mode, `FinancialMonteCarlo.SerialMode()` (default) or `FinancialMonteCarlo.CudaMode()` with CUDA.jl loaded; `FinancialMonteCarlo.with_mode(method, mode)` changes it.
"""
struct CosMethod{G <: Union{CosTerms, CosPlannedTerms, Tolerance}, modeType <: FinancialMonteCarlo.AbstractMode} <: FinancialFFT.AbstractIntegralMethod{G}
    grid::G
    mode::modeType
    function CosMethod(grid::G, mode::modeType) where {G <: Union{CosTerms, CosPlannedTerms, Tolerance}, modeType <: FinancialMonteCarlo.AbstractMode}
        return new{G, modeType}(grid, mode)
    end
end
CosMethod(N::Integer, mode::FinancialMonteCarlo.AbstractMode) = CosMethod(CosTerms(N), mode)
CosMethod(N::Integer; tail::CosTail = nothing, mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = CosMethod(CosTerms(N, tail), mode)
CosMethod(ε::AbstractFloat; gradient_tolerance::Union{Nothing, Real} = nothing, N_max::Integer = 2^20, mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = CosMethod(Tolerance(ε, N_max, gradient_tolerance), mode)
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
# min and max through <: those of dual numbers go through isless, which reads the bits of a float as an integer: an
# obstacle to Enzyme over ForwardDiff. A NaN in x stays.
smaller(x, y) = ifelse(y < x, y, x)
larger(x, y) = ifelse(y > x, y, x)

# g_k W for the exponent ψ_re + i ψ_im at u, x the distance of the drift from the start of the range; first flags k = 0.
@inline @muladd cos_density_coefficient(ψ_re, ψ_im, u, x, first) = (1 + !first) * (exp_lane(ψ_re) * cos_lane(u * x + ψ_im))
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
@inline cos_term_coefficient(::Val{:vanilla}, ψ, u, x, W) = cos_density_coefficient(FinancialFFT.real(ψ), FinancialFFT.imag(ψ), u, x, false) / (W * @muladd(1 + u * u))
@inline cos_term_coefficient(::Val{:binary}, ψ, u, x, W) = cos_density_coefficient(FinancialFFT.real(ψ), FinancialFFT.imag(ψ), u, x, false) / W
# One option: one reduction over the terms, each the density coefficient times the integral of the payoff.
function cos_put_device(kind, ψ, u, x, a_K::Number, W)
    l, h = cos_payoff_length(a_K, W), cos_payoff_end(a_K, W)
    return cos_first_term(kind, l, h, W) + cos_payoff_sum(kind, cos_term_coefficient.(Ref(kind), ψ, u, x, W), u, l, h)
end
# A smile: S_j with one cos per term and strike, C_k = r_k exp(i p_k), whose modulus and phase have closed forms (no hypot
# nor atan of two coefficients that underflow to zero together, where they have no derivative). Vanilla: C_k = Re C_k (1 + i / u_k);
# binary: C_k = i Im C_k and cos(u l + π / 2) = -sin(u l). Its reverse rule is in src/03_utils/cos_payoff_sums.jl (#160).
cos_put_device(kind, ψ, u, x, a_K, W) = cos_smile_put(kind, ψ, u, x, a_K, W)
function cos_smile_put(kind, ψ, u, x, a_K, W)
    r = cos_modulus.(Ref(kind), ψ, u, x, W)
    p = cos_phase.(Ref(kind), u)
    l = cos_payoff_length.(a_K, W)
    return cos_put_sums(kind, lazy_sums(phased_cos, 1, r, p, u, transpose(l)), r, p, l, a_K, W)
end
@inline cos_modulus(kind::Val{:vanilla}, ψ, u, x, W) = -cos_term_coefficient(kind, ψ, u, x, W) * sqrt(@muladd(1 + u * u)) / u
@inline cos_modulus(kind::Val{:binary}, ψ, u, x, W) = -cos_term_coefficient(kind, ψ, u, x, W) / u
cos_phase(::Val{:vanilla}, u) = atan(inv(u))
cos_phase(::Val{:binary}, u) = oftype(u, pi) / 2
cos_put_sums(::Val{:vanilla}, S, r, p, l, a_K, W) = cos_vanilla_sums.(S, cos_total(r, p), l, a_K, W)
cos_put_sums(::Val{:binary}, S, _, _, l, _, W) = @. l / W + S
@inline cos_vanilla_sums(S, C, l, a_K, W) = (h = cos_payoff_end(a_K, W); @muladd(cos_first_term(Val(:vanilla), l, h, W) + exp_or_zero(h) * S - exp_or_zero(h - l) * C))

# The range [a, b] of log(S_T / S0) and the number of terms N of a CosMethod, for this model and payoff:
# cos_range_and_terms(method.grid, model, und, zero_rate, payoff). N, the tail probabilities of the range and the optima of
# its Chernoff bound are constants for differentiation (cos_bound_and_terms, on the values); the range is the bound at
# those optima, with its derivatives (#64, D-016). With a constant range the derivatives were those of a series whose
# range does not follow the parameters: once it has not converged, they are not the derivatives of the price
# (FinancialCalibrator.jl#66: a Heston calibration with CosMethod(128) stopped, its gradient 9% off near the optimum).
function cos_range_and_terms(grid, model, und, zero_rate, opt)
    s_minus, s_plus, log_tail, N = cos_bound_and_terms(grid, model, und, zero_rate, opt)
    T = opt.T
    drift = FinancialMonteCarlo.integral(zero_rate.r, T) - FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T)
    a, b = cos_range(model, T, drift, log_tail, (s_minus, s_plus))
    return a, b, N
end
# The constants of the fixed form: the optima of the range at its tail (1e-14 by default, the range of
# compute_chernorff_limits), N as given.
function cos_bound_and_terms(grid, model, und, zero_rate, opt)
    T = v_value_mod(opt.T)
    rT = v_value_mod(FinancialMonteCarlo.integral(zero_rate.r, T))
    dT = v_value_mod(FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T))
    FT = float_type(rT - dT, T)
    log_tail = map(ignore_derivatives_mod, cos_log_tail(grid.tail, FT))
    return cos_optima(grid, model, T, log_tail)..., log_tail, grid.N
end
# Those of a tolerance, at the parameters it was resolved for: nothing to search.
cos_bound_and_terms(grid::CosPlannedTerms{<:Any, <:Any, <:TailOptimum}, model, und, zero_rate, opt) = (grid.lower, grid.upper, map(log, grid.tail), grid.N)
# The optima of the two sides of the range, for the log of the tail probability of each, and the range [a, b] at those optima. A plan starts their
# searches from the optima it keeps.
cos_optima(_, model, T, log_tail) = cos_optima(model, T, log_tail)
function cos_optima(model, T, log_tail)
    s_min, toll = cos_search_parameters(log_tail)
    return chernoff_optimum_constant(model, T, log_tail[1], s_min, toll, -1), chernoff_optimum_constant(model, T, log_tail[2], s_min, toll, 1)
end
function cos_optima(grid::CosPlannedTerms, model, T, log_tail)
    s_min, toll = cos_search_parameters(log_tail)
    return chernoff_optimum_constant(model, T, log_tail[1], s_min, toll, -1, grid.lower), chernoff_optimum_constant(model, T, log_tail[2], s_min, toll, 1, grid.upper)
end
cos_search_parameters(::Tuple{FT, FT}) where {FT} = one(FT), sqrt(eps(FT))
function cos_range(model, T, drift, log_tail, optima)
    driftT = drift - FinancialFFT.characteristic_exponent_i(1, model, T)
    return chernoff_extremum(model, T, log_tail[1], optima[1], -1, driftT), chernoff_extremum(model, T, log_tail[2], optima[2], 1, driftT)
end
# The log of the tail probability of each side of the fixed form: that of compute_chernorff_limits by default, or the ones given.
cos_log_tail(::Nothing, ::Type{FT}) where {FT} = cos_log_tail(scaled_tolerance(FT, 1e-14), FT)
cos_log_tail(tail::Real, ::Type{FT}) where {FT} = cos_log_tail((tail, tail), FT)
cos_log_tail(tail::Tuple, ::Type{FT}) where {FT} = map(t -> log(to_float_type(FT, t)), tail)

# Envelope of the cosine coefficients of the put of a strike whose range pays on [a, h] = [h_j - l_j, h_j], per unit of
# strike (k >= 1, the factor 2 included), at the frequency u:
# - vanilla: 2 [e^a - e^h (cos(uL) - sin(uL) / u)] / (1 + u²), below 2 [e^a + e^h √(1 + 1/u²)] / (1 + u²): decays like 1/u²;
# - binary: 2 sin(uL) / u, below 2 min(L, 1/u), L = h - a.
# Times the strike K it grows with K (K e^a_j = S0 e^a for every strike, K e^h_j = min(K, S0 e^b)), and so does the binary
# one: the envelope at the largest strike covers the smile.
# Vanilla: the fields are e^a and e^h; binary: L.
struct CosVanillaEnvelope{FT}
    exp_a::FT
    exp_h::FT
end
struct CosBinaryEnvelope{FT}
    L::FT
end
cos_payoff_envelope(::VanillaPayoff, a, h) = CosVanillaEnvelope(exp(v_value_mod(a)), exp(v_value_mod(h)))
cos_payoff_envelope(::BinaryPayoff, a, h) = CosBinaryEnvelope(v_value_mod(h - a))
@inline (e::CosVanillaEnvelope)(u) = 2 * @muladd(e.exp_h * BranchFreeMath.sqrt(1 + inv(u * u)) + e.exp_a) / @muladd(1 + u * u)
@inline (e::CosBinaryEnvelope)(u) = 2 * min(e.L, inv(u))

# CosMethod(ε): the price is P Σ_k c_k cos(…) with P = K e^{-rT} (vanilla) or e^{-rT} (binary) and |c_k| below
# envelope(u_k) |φ(u_k)| / (b - a), u_k = k π / (b - a), so that Σ_{k > N} ≈ (1/π) ∫_{u_N}^∞ envelope |φ| du, the
# integral of the Lewis and Carr-Madan bounds (truncation_frequency_bound, fft_parameters.jl). Two errors, ε / 2 each:
# - the range: the series with φ, the transform of the whole density, prices exactly the even 2(b - a)-periodic
#   extension of the put (its coefficients are absolutely summable), so its error is E|put - extension| outside [a, b]; ε / 4 a side
#   (cos_tails below, #174).
# - the series: the smallest u* whose tail integral is below ε / 2, and N = ceil(u* (b - a) / π).
# With a gradient tolerance ε_g, the terms of the relative derivatives θ ∂/∂θ get ε_g / 2 in the same way, for the largest of them (CosGradientModulus).
# The range of log(S_T / S0) for the tail probabilities, its width, and the envelope of the payoff coefficients on the range of
# the largest strike.
function cos_range_and_envelope(model, T, log_tail, drift, S0, K_max, opt)
    optima = cos_optima(model, T, log_tail)
    lims = cos_range(model, T, drift, log_tail, optima)
    W = lims[2] - lims[1]
    a = lims[1] + log(S0 / K_max)
    h = cos_payoff_end(a, W)
    return optima, W, cos_payoff_envelope(opt, h - cos_payoff_length(a, W), h)
end
# |term| of the series at the frequency u, up to 1 / (b - a): a callable, not a closure over a reassigned envelope (a
# boxed variable makes the pricer not inferred).
struct CosTermModulus{E, M}
    envelope::E
    exponent::M # exponent_of_values
end
@inline (m::CosTermModulus)(u) = m.envelope(u) * exp_lane(real(m.exponent(complex(zero(u), u))))

# The same for a gradient tolerance (#151, #173, D-042): the term is (P / W) c(u) Re exp(ψ(u) + i u x), x the distance of the drift from the start of the
# range, and with ' the relative derivative in the spot, a rate or a parameter, a = W' / W, its derivative is below
#   (P / W) |φ(u)| (|c'| + |c| (|P' / P - a| + |ψ'| + |a| |u ∂ψ/∂u| + u |x' - a x|)),
# since u' = -a u. |c'| has a bound of its own (cos_slope_envelope). Nothing is guessed from the size of ψ: every ' is a difference of the same quantity at
# the parameter θ and at θ (1 - h), h = √eps, for the model of a user too. The step is towards zero, so that the parameter stays in its domain. It is a size
# and not a derivative that is returned: a few digits are enough.
# The slopes of one parameter, h times the relative derivatives, in absolute value: a, h' - l', h', l' - a l, P' / P - a and x' - a x.
struct CosSlope{FT}
    width::FT
    start::FT
    stop::FT
    length::FT
    scale::FT
    phase::FT
end
# |c'(u)|, c = 2 (e^(h-l) - e^h q) / (1 + u²), q = cos(u l) - sin(u l) / u: |q| is below √(1 + 1/u²), and |q'| below u |l' - a l| √(1 + 1/u²) + |a| / u.
# For a binary c = 2 sin(u l) / u. Written with c, the envelope of |c|.
@inline @muladd function cos_slope_envelope(e::CosVanillaEnvelope, s, u, c)
    root, inv_den = BranchFreeMath.sqrt(1 + inv(u * u)), inv(1 + u * u)
    return 2 * inv_den * (e.exp_a * s.start + e.exp_h * (root * (s.stop + u * s.length) + s.width / u) + s.width * (u * u) * c)
end
@inline cos_slope_envelope(::CosBinaryEnvelope, s, u, c) = @muladd 2 * s.length + s.width * c
# What a block of 16 nodes needs of each one: u, ψ, the envelope of |c|, |ψ(u) - ψ(u (1 - h))| and the largest bound so far.
struct CosNodes{FT}
    u::Vector{FT}
    ψ::Vector{Complex{FT}}
    c::Vector{FT}
    dψ_du::Vector{FT}
    largest::Vector{FT}
    CosNodes{FT}() where {FT} = new{FT}(ntuple(i -> i == 2 ? Vector{Complex{FT}}(undef, 16) : Vector{FT}(undef, 16), Val(5))...)
end
# The modulus is the largest over the parameters, times ε / ε_g, or that of the price: one sum compared with ε / 2 covers both.
struct CosGradientModulus{E, M, FT}
    price::CosTermModulus{E, M}
    slopes::Vector{CosSlope{FT}} # for the spot, the rate, the dividend, and each parameter of the model
    exponents::Vector{M} # of the model at θ (1 - h), for each parameter
    h::FT
    weight::FT # ε / ε_g
    nodes::CosNodes{FT}
end
# One loop over the nodes for each parameter, so that each one vectorizes: with the loop over the parameters inside, the choice took up to three times longer.
function trapezoid_terms!(terms, m::CosGradientModulus{<:Any, <:Any, FT}, log_u, i, stride, weight) where {FT}
    (; u, ψ, c, dψ_du, largest) = m.nodes
    envelope, exponent, less = m.price.envelope, m.price.exponent, 1 - m.h
    @inbounds @simd ivdep for k in eachindex(terms)
        u_k = exp_lane(log_u[max(i - stride * (k - 1), 1)])
        ψ_k = exponent(complex(zero(u_k), u_k))
        u[k], ψ[k], c[k], largest[k] = u_k, ψ_k, envelope(u_k), zero(FT)
        dψ_du[k] = complex_modulus(ψ_k - exponent(complex(zero(u_k), u_k * less)))
    end
    n_market = length(m.slopes) - length(m.exponents)
    for j in eachindex(m.slopes)
        largest_slope!(m.nodes, eachindex(terms), envelope, m.slopes[j], m.h, j > n_market ? m.exponents[j-n_market] : nothing)
    end
    @inbounds @simd ivdep for k in eachindex(terms)
        terms[k] = weight * u[k] * exp_lane(real(ψ[k])) * max(c[k], m.weight * largest[k] / m.h)
    end
    return terms
end
@inline complex_modulus(z) = BranchFreeMath.sqrt(abs2(z))
# |ψ(u)| of the model minus that of the shifted one; the spot and the rates are not in ψ
@inline exponent_slope(exponent, ψ, u) = complex_modulus(ψ - exponent(complex(zero(u), u)))
@inline exponent_slope(::Nothing, _, u) = zero(u)
function largest_slope!(nodes, indices, envelope, s, h, shifted)
    (; u, ψ, c, dψ_du, largest) = nodes
    @inbounds @simd ivdep for k in indices
        scale = @muladd(s.scale + exponent_slope(shifted, ψ[k], u[k]) + s.width * (dψ_du[k] / h) + u[k] * s.phase)
        largest[k] = max(largest[k], @muladd(cos_slope_envelope(envelope, s, u[k], c[k]) + c[k] * scale))
    end
    return nothing
end
# The tolerance of the range: ε, or less for a gradient tolerance ε_g. The error of an end is exp(κ(s) - s x) at most, x its distance, and θ ∂/∂θ
# brings down s x or up to 2 κ(s) (exact for σ in Black Scholes), both of the size of 2L, L = -log(ε_g / 4P) (#174).
cos_range_tolerance(::Nothing, ε, P) = ε
function cos_range_tolerance(gradient_tolerance, ε, P)
    ε_g = to_float_type(typeof(ε), gradient_tolerance)
    return min(ε, ε_g / max(one(ε), 2 * log(4 * P / ε_g)))
end

# The range of CosMethod(ε): the ends where the error of the periodic extension is ε / 4 on each side (#174). The extension mirrors a path beyond an
# end back into the range, so the path costs the difference of the payoffs there, not the strike. With y = log(S_T / S0), a path at a distance t
# costs, before the discount:
# - lower end, a - t priced as a + t, vanilla: at most 2 S0 e^a sinh(t), for every strike;
# - upper end, vanilla: nothing up to 2b - k, k = log(K / S0), where the mirror image reaches the strike; K (1 - e^-t) at a distance t beyond it;
# - binary: nothing up to 2b - k on the right and 2a - k on the left, 1 beyond.
# Chernoff: E[f(t)] <= E[exp(s y)] exp(-s end) sup_t f(t) exp(-s t), and the sup in closed form: its log is convex in s (a supremum of lines), so the
# search of a tail finds the best s of these bounds too. The factor e^a adds 1 to s on the lower side.
# bound: the exponential moment bound of the model on that side, computed once for the searches of an end.
# side: :lower and :upper with the payoff, :lower_tail and :upper_tail for the probability of the tail alone.
struct RangeErrorExponent{side, M, TT, FT}
    model::M
    T::TT
    bound::FT
    RangeErrorExponent{side}(model::M, T::TT, bound::FT) where {side, M, TT, FT} = new{side, M, TT, FT}(model, T, bound)
end
(e::RangeErrorExponent{:lower})(p) = FinancialFFT.characteristic_exponent_i(1 - p, e.model, e.T) + first_order(p, (xlogx(real(p) - 2) - xlogx(real(p))) / 2, log1p(-2 / real(p)) / 2)
(e::RangeErrorExponent{:upper})(s) = FinancialFFT.characteristic_exponent_i(s, e.model, e.T) + first_order(s, xlogx(real(s)) - xlogx(real(s) + 1), -log1p(1 / real(s)))
(e::RangeErrorExponent{:upper_tail})(s) = FinancialFFT.characteristic_exponent_i(s, e.model, e.T)
(e::RangeErrorExponent{:lower_tail})(s) = FinancialFFT.characteristic_exponent_i(-s, e.model, e.T)
exponential_moment_bound(e::RangeErrorExponent) = e.bound
exponential_moment_bound(e::RangeErrorExponent{:lower}) = e.bound + 1
complex_step(s, e::RangeErrorExponent) = complex_step(s, e.model)
xlogx(x) = x * log(x)
# f at x + ih for the complex step h, from f(x) and f'(x): real logs.
first_order(::Real, f, df) = f
first_order(z::Complex, f, df) = complex(f, imag(z) * df)

# The distance at which the bound is below exp(log_error), and its s as the order of the moment. The search is to 1%: every s gives a valid
# distance, about 1e-4 longer than the best one.
function mirrored_distance(exponent, log_error::FT, s_min) where {FT}
    s = chernoff_optimum(exponent, log_error, to_float_type(FT, s_min), to_float_type(FT, 1 // 100))
    return convert(FT, v_value_mod(compute_ts(s, exponent, log_error))), convert(FT, moment_order(exponent, s))
end
moment_order(exponent, s) = s
moment_order(::RangeErrorExponent{:lower}, p) = p - 1

# The distances of the two ends from driftT, each with an s where the slope of the exponent is beyond it. bounds: the exponential moment
# bounds of the lower and of the upper side.
function cos_end_distances(::VanillaPayoff, model, T, bounds, setup)
    (; S0, rT, driftT, K_max, ε) = setup
    log_error = log(ε / (4 * K_max)) + rT
    # sinh(t) exp(-s t) is bounded for s > 1 only: with fewer moments on that side, the strike for each path
    lower = bounds[1] > 7 // 2 ? mirrored_distance(RangeErrorExponent{:lower}(model, T, bounds[1]), log(ε / (8 * S0)) + rT - driftT, 5 // 2) : mirrored_distance(RangeErrorExponent{:lower_tail}(model, T, bounds[1]), log_error, 1)
    return lower, mirrored_end(mirrored_distance(RangeErrorExponent{:upper}(model, T, bounds[2]), log_error, 1), log(K_max / S0) - driftT)
end
function cos_end_distances(::BinaryPayoff, model, T, bounds, setup)
    (; S0, rT, driftT, K_min, K_max, ε) = setup
    log_error = log(ε / 4) + rT
    return mirrored_end(mirrored_distance(RangeErrorExponent{:lower_tail}(model, T, bounds[1]), log_error, 1), driftT - log(K_min / S0)), mirrored_end(mirrored_distance(RangeErrorExponent{:upper_tail}(model, T, bounds[2]), log_error, 1), log(K_max / S0) - driftT)
end
# The end whose mirror sends the distance to the strike; the distance itself where the strike is beyond it.
mirrored_end((distance, s), strike) = (min(distance, (distance + strike) / 2), s)

# The log of the tail probability whose Chernoff bound is at a distance x: min_s κ(s) - s x, where κ'(s) = x, below s_high. In the
# coordinates of chernoff_optimum κ' - κ'(0) is close to a line, for a Gaussian and near the pole at the moment bound. To 1%
# in s: an error δ moves it by O(δ²).
function chernoff_log_tail(exponent, x::FT, s_high::FT, log_tail_max::FT) where {FT}
    κ_and_slope(s) = (h = complex_step(s, exponent); κ = exponent(@muladd s + im * h); (v_value_mod(FinancialFFT.real(κ)), v_value_mod(FinancialFFT.imag(κ)) / h))
    s_low = s_high / 1024
    center = last(κ_and_slope(s_low))
    # an end this close to the center: the largest tail
    x > center || return log_tail_max
    residual(s) = log(max(last(κ_and_slope(s)) - center, eps(FT) * (x - center)) / (x - center))
    r_low, r_high = log(eps(FT)), residual(s_high)
    toll = to_float_type(FT, 1 // 100)
    B = convert(FT, exponential_moment_bound(exponent))
    s = !(r_high > 0) ? s_high : isfinite(B) ? brent_in_coordinate(BoundedCoordinate(B), residual, s_low, s_high, r_low, r_high, toll) : brent_in_coordinate(UnboundedCoordinate(), residual, s_low, s_high, r_low, r_high, toll)
    return min(log_tail_max, convert(FT, first(κ_and_slope(s)) - s * x))
end
# The tail probabilities of the two ends of the range, never above 1e-4: a tolerance near the price itself would leave no range.
function cos_tails(opt, model, T, setup)
    FT = typeof(setup.ε)
    bounds = convert(FT, exponential_moment_bound(model, -1, T)), convert(FT, exponential_moment_bound(model, 1, T))
    (x_lower, s_lower), (x_upper, s_upper) = cos_end_distances(opt, model, T, bounds, setup)
    log_tail_max = log(to_float_type(FT, 1e-4))
    return exp(chernoff_log_tail(RangeErrorExponent{:lower_tail}(model, T, bounds[1]), x_lower, s_lower, log_tail_max)), exp(chernoff_log_tail(RangeErrorExponent{:upper_tail}(model, T, bounds[2]), x_upper, s_upper, log_tail_max))
end
# What a slope compares, at the optima and the tails of the range: its width and x, the length and the end of the payoff of the smallest and of the largest
# strike, and log P.
function cos_geometry(model, T, log_tail, optima, S0, rT, dT, K_min, K_max)
    a, b = cos_range(model, T, rT - dT, log_tail, optima)
    W = b - a
    a_min, a_max = a + log(S0 / K_min), a + log(S0 / K_max)
    return (; W, x = rT - dT - characteristic_exponent_i(1, model, T) - a, l_min = cos_payoff_length(a_min, W), l = cos_payoff_length(a_max, W), h = cos_payoff_end(a_max, W), log_P = -rT)
end
# l' - a l is linear in the strike where it is not zero: the largest of the two ends of a smile.
function CosSlope(g, shifted)
    d = map(-, g, shifted)
    a = d.W / g.W
    return CosSlope(abs(a), abs(d.h - d.l), abs(d.h), max(abs(@muladd(d.l - a * g.l)), abs(@muladd(d.l_min - a * g.l_min))), abs(d.log_P - a), abs(@muladd(d.x - a * g.x)))
end
cos_modulus_of(::Nothing, price, model, T, log_tail, optima, setup) = price
function cos_modulus_of(gradient_tolerance, price, model, T, log_tail, optima, setup)
    (; S0, rT, dT, K_min, K_max, ε) = setup
    FT = typeof(ε)
    h = sqrt(eps(FT))
    less = 1 - h
    parameters = to_float_type.(FT, v_value_mod.(FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))))
    models = [FinancialMonteCarlo.with_parameters(model, [ifelse(i == j, less * p, p) for (i, p) in enumerate(parameters)]) for j in eachindex(parameters)]
    geometry(model, S0, rT, dT) = map(x -> to_float_type(FT, x), cos_geometry(model, T, log_tail, optima, S0, rT, dT, K_min, K_max))
    g = geometry(FinancialMonteCarlo.with_parameters(model, parameters), S0, rT, dT)
    slopes = [CosSlope(g, shifted) for shifted in vcat([geometry(model, S0 * less, rT, dT), geometry(model, S0, rT * less, dT), geometry(model, S0, rT, dT * less)], [geometry(m, S0, rT, dT) for m in models])]
    return CosGradientModulus(price, slopes, [exponent_of_values(m, T) for m in models], h, ε / to_float_type(FT, gradient_tolerance), CosNodes{FT}())
end

# The size of CosMethod(ε): the optima of the range, its tail probabilities and N.
function fixed_size(method::CosMethod{<:Tolerance}, model, und, zero_rate, opt)
    grid = method.grid
    _, T, S0, rT, dT, K_min, K_max, corr, ε = fft_error_setup(model, und, zero_rate, opt, grid.ε)
    P = opt isa BinaryPayoff ? exp(-rT) : K_max * exp(-rT)
    drift = rT - dT
    # constants: a dual tail reaches the bracketing of the Chernoff optimum (ForwardDiff, large strikes)
    tail = map(ignore_derivatives_mod, cos_tails(opt, model, T, (; S0, rT, driftT = drift - corr, K_min, K_max, ε = cos_range_tolerance(grid.gradient_tolerance, ε, P))))
    optima, bma, envelope = cos_range_and_envelope(model, T, map(log, tail), drift, S0, K_max, opt)
    modulus = cos_modulus_of(grid.gradient_tolerance, CosTermModulus(envelope, exponent_of_values(model, T)), model, T, map(log, tail), optima, (; S0, rT, dT, K_min, K_max, ε))
    u_star = ignore_derivatives_mod(truncation_frequency_bound(modulus, P, ε / 2, ε))
    # compared before the conversion: at extreme parameters (a trial point of a calibration) it does not fit an Int
    terms = ceil(u_star * bma * invπ)
    terms <= grid.size_max || throw(ArgumentError("a tolerance of $(grid.ε) needs $terms terms, more than N_max = $(grid.size_max)"))
    return @set method.grid = CosPlannedTerms(max(8, Int(terms)), tail, optima...)
end

"""
    FinancialFFT.cos_fixed_method(method::CosMethod, model, und, zero_rate, payoff)

The `CosMethod(N; tail)` that prices `payoff` as `method` does at these parameters: `method` itself for a fixed
`CosMethod(N; tail)`; for `CosMethod(ε)`, the terms and the tail it chooses there, so that the same prices follow
without choosing them again at every pricing (FinancialCalibrator.jl#55 chooses them once per maturity).
"""
cos_fixed_method(method::CosMethod{<:FixedSize}, model, und, zero_rate, opt) = method
function cos_fixed_method(method::CosMethod{<:Tolerance}, model, und, zero_rate, opt)
    grid = fixed_size(method, model, und, zero_rate, opt).grid
    return CosMethod(grid.N; tail = grid.tail, mode = method.mode)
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

function pricer(mcProcess::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, r::FinancialMonteCarlo.AbstractZeroRateCurve, method::CosMethod{<:FixedSize}, opt_::FourierPayoff)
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
    return option_from_put(cos_put(opt, v_char_exp, u, drift - a, a_K, W, du, mode), S0 * exp(-dT), df, opt)
end
