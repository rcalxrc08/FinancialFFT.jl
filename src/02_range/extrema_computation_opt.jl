using FinancialMonteCarlo, MuladdMacro, ChainRulesCore

# The exponent of a Chernoff bound, s -> log E[exp(mul s X_T)]: P(mul (X_T - E) > t) <= exp(exponent(s) - s t) for every
# admissible s > 0. Other bounds (the aliasing of the Carr-Madan methods, fft_parameters.jl) define their own exponent,
# with complex_step and exponential_moment_bound methods.
struct TailExponent{M, TT, I}
    model::M
    T::TT
    mul::I
end
(e::TailExponent)(s) = FinancialFFT.characteristic_exponent_i(e.mul * s, e.model, e.T)
exponential_moment_bound(e::TailExponent) = exponential_moment_bound(e.model, e.mul, e.T)

# t(s) = (exponent(s) - log ε) / s: the tail beyond t(s) has probability at most ε.
compute_ts(s, exponent, log_epss) = @muladd inv(s) * (exponent(s) - log_epss)
compute_ts(s, model, T, log_epss, mul) = compute_ts(s, TailExponent(model, T, mul), log_epss)

# One step sqrt(eps(s)) for every model. In Heston, where γ is imaginary, the imaginary parts of exp(-γT) and of the
# logarithm cancel, and their rounding is divided by the step along with κ′: with a step eps(s) (HestonProcess(0.3, 0.2, 0,
# 1.5, -0.7, 0.04), T = 0.001, lower tail) κ′ came out 0.0697 instead of 0.1216, and the end of the range -0.0661 instead of
# -0.0500. On the other models the two steps give the same range (#149).
complex_step(s, model) = sqrt(eps(s))
complex_step(s, e::TailExponent) = complex_step(s, e.model)

# t'(s) = (g(s) - L) / s², with g(s) = s κ'(s) - κ(s) for the exponent κ and L = -log ε. For a convex κ, g'(s) = s κ''(s) > 0:
# g - L changes sign at most once, from negative to positive, at the only stationary point of t, its minimum. g comes from
# one complex step, κ(s + ih) = κ(s) + ih κ'(s) + O(h²): the real part is κ(s), the imaginary one over h is κ'(s).
function chernoff_g(s, exponent, h = complex_step(s, exponent))
    κ_s = exponent(@muladd s + im * h)
    κ = v_value_mod(FinancialFFT.real(κ_s))
    dκ = v_value_mod(FinancialFFT.imag(κ_s)) / h
    return @muladd s * dκ - κ
end

# The s with g(s) = L if g were Gaussian (g(s) = κ''(0) s² / 2, exact for Black Scholes), from g at one s: it scales like
# 1 / sqrt(T) for every Lévy model, and heavier tails have the root below it. Doubles s when g(s) <= 0 (an exponent with
# κ(0) > 0, the aliasing one of fft_parameters.jl).
gaussian_root_guess(s, g, L) = g > 0 ? s * sqrt(L / g) : 2 * s

# Brent's method (Brent 1973, ch. 4) for the root of f in [a, b], with f(a) and f(b) of opposite signs: inverse quadratic
# interpolation or secant steps, kept inside the bracket and replaced by bisection when they do not shrink it fast
# enough, down to a width xtol. Never evaluates f outside [a, b].
@muladd function brent_root(f, a, b, f_a, f_b, xtol, max_iterations = 100)
    c, f_c = a, f_a
    d = e = b - a
    for _ = 1:max_iterations
        if signbit(f_b) == signbit(f_c)
            c, f_c = a, f_a
            d = e = b - a
        end
        if abs(f_c) < abs(f_b)
            a, b, c = b, c, b
            f_a, f_b, f_c = f_b, f_c, f_b
        end
        tol = 2 * eps(abs(b)) + xtol / 2
        m = (c - b) / 2
        (abs(m) <= tol || iszero(f_b)) && return b
        if abs(e) >= tol && abs(f_a) > abs(f_b)
            s = f_b / f_a
            if a == c # secant
                p, q = 2 * m * s, 1 - s
            else # inverse quadratic interpolation
                q, r = f_a / f_c, f_b / f_c
                p = s * (2 * m * q * (q - r) - (b - a) * (r - 1))
                q = (q - 1) * (r - 1) * (s - 1)
            end
            p > 0 ? (q = -q) : (p = -p)
            if 2 * p < min(3 * m * q - abs(tol * q), abs(e * q))
                e, d = d, p / q
            else
                d = e = m
            end
        else
            d = e = m
        end
        a, f_a = b, f_b
        b += abs(d) > tol ? d : copysign(tol, m)
        f_b = f(b)
    end
    return b
end

# Supremum of the s > 0 such that E[exp(mul * s * X)] is finite, i.e. characteristic_exponent_i(mul * s, model) is defined:
# beyond it the exponent returns meaningless finite values and the Chernoff bound does not hold.
exponential_moment_bound(model, mul) = Inf
exponential_moment_bound(model::FinancialMonteCarlo.KouProcess, mul) = v_value_mod(mul > 0 ? model.λ₊ : model.λ₋)
# Positive root in s of 1 - a s² - mul b s = 0, where the argument of the log (VG) or of the sqrt (NIG) vanishes. Without the
# difference of two close numbers when mul b > 0 and b² is well above 4a (a small σ next to θ): in Float32 the bound was off by up to
# 1.4e-3 (relative), past the sqrt(eps) that the search keeps below it, and the argument there was negative.
function quadratic_moment_bound(a, b, mul)
    a, b = v_value_mod(a), mul * v_value_mod(b)
    q = sqrt(b^2 + 4 * a)
    return b > 0 ? 2 / (q + b) : (q - b) / (2 * a)
end
exponential_moment_bound(model::FinancialMonteCarlo.VarianceGammaProcess, mul) = quadratic_moment_bound(model.σ^2 * model.κ / 2, model.θ * model.κ, mul)
exponential_moment_bound(model::FinancialMonteCarlo.NormalInverseGaussianProcess, mul) = quadratic_moment_bound(model.σ^2 * model.κ, 2 * model.θ * model.κ, mul)

# The bound of a Lévy process does not depend on the maturity.
exponential_moment_bound(model, mul, T) = exponential_moment_bound(model, mul)
# Inverse of the time at which E[exp(z X_t)] explodes for a real z, i.e. of the first zero of
# cosh(γ t / 2) + β sinh(γ t / 2) / γ: zero where the moments never explode. Continuous and finite everywhere, also at
# D = 0, where both branches tend to -β / 2 (to 0 for β > 0): no Inf to divide by in the residual of the bound.
@muladd function heston_explosion_rate(z, κ_s, ρσ, σ²)
    0 <= z <= 1 && return zero(κ_s)
    β = κ_s - ρσ * z
    D = κ_s^2 + z * (σ² - 2 * κ_s * ρσ + z * (ρσ^2 - σ²))
    if D < 0
        q = sqrt(-D)
        return q / (2 * atan(q, -β))
    end
    β >= 0 && return zero(κ_s)
    γ = sqrt(D)
    return γ / log((β - γ) / (β + γ))
end
# The moments of Heston explode in finite time: the domain of E[exp(mul * s * X_T)] is an interval, shrinking as T grows.
# Its end solves T / τ(s) = 1 for the explosion time τ, written with the rate 1 / τ (zero before the s where τ becomes
# finite): T / τ - 1 is continuous, -1 before that s and increasing after, so the doubling
# from s = 1 brackets the root and Brent's method solves it: 0.7 µs against 4.3 µs for a bisection to the same tolerance,
# which was half the Heston range after issue #38. Returns an s where the moments are still finite, in the float type of the
# model and the maturity, to a tolerance of that type (scaled_tolerance): a Float64 1e-12 made the search of a Float32 model
# not inferred, and is far below what Float32 resolves (#159).
function exponential_moment_bound(model::FinancialMonteCarlo.HestonProcess, mul, T, max_doublings = 60, toll = scaled_tolerance(float_type(model.κ, T), 1e-12))
    κ_s, ρσ, σ² = v_value_mod(model.κ + model.λ), v_value_mod(model.ρ * model.σ), v_value_mod(model.σ^2)
    residual(s) = T * heston_explosion_rate(mul * s, κ_s, ρσ, σ²) - 1
    FT = float_type(κ_s, T)
    s_low, s_high = zero(FT), one(FT)
    f_low, f_high = -one(FT), residual(s_high)
    xtol = FT(toll)
    n = 0
    while signbit(f_high)
        n == max_doublings && return oftype(s_high, Inf)
        s_low, s_high, f_low = s_high, 2 * s_high, f_high
        f_high = residual(s_high)
        n += 1
    end
    s = brent_root(residual, s_low, s_high, f_low, f_high, xtol * s_high)
    # Brent's estimate is within its tolerance of the root, on either side: step back to the finite side
    while !signbit(residual(s))
        s -= 2 * eps(s) + xtol * s
    end
    return s
end

# The s minimising t(s), a constant for differentiation (exponent and log_epss without derivatives), to a relative
# tolerance toll. Any admissible s gives a valid bound, t(s) >= t(s*), and t'(s*) = 0, so an error δ in s moves t(s) by
# O(t''(s*) δ²) only: a tolerance sqrt(eps) gives t to about eps (issue #38).
# The bracket starts at s_min (if the bound is already increasing there, the minimum is below it, for very long maturities
# or large volatilities, and t(s_min) is still a valid, wider, bound) and at the Gaussian guess from s_min, beyond the root
# for the heavier tails of every model in the package; while it is not, the upper end moves to the next guess, at least
# doubled, never beyond the exponential moment bound B (if t still decreases there, the bound itself is the best
# admissible s). A guess where the exponent overflows (g not finite: far beyond the root, where κ is of the order of L)
# is halved towards the lower end.
# Then Brent's method, in the coordinates u = log(s / (B - s)) (log s for B = ∞) and log(g - g0) (g0 = 0 for the tails,
# g0 < g(s_lo) for an exponent with g(s_lo) <= 0, the aliasing one of fft_parameters.jl), which keep the root and the
# signs: there g is a line both for the Gaussian (slope 2) and near a pole of the exponent at B (Kou, VG, NIG, Heston).
# On g itself the interpolation lands next to the lower end, step after step, and ends in bisection (g grows like
# exp(s²) in Merton, and the root of NIG is 4e-6 below B relative): 12-30 evaluations of the exponent per range (both
# tails) on the models of the tests against 102-115 of a bisection to 1e-14 in [1, 50]. A tolerance toll on u is one
# on log s, since d log s = du (B - s) / B.
chernoff_optimum(exponent, log_epss, s_min, toll) = first(chernoff_optimum_and_bound(exponent, log_epss, s_min, toll))
# With the exponential moment bound B, which polished_optimum needs too.
function chernoff_optimum_and_bound(exponent, log_epss, s_min, toll, max_steps = 60)
    FT = typeof(s_min)
    L = -log_epss
    B = convert(FT, exponential_moment_bound(exponent))
    # never evaluate at B, where the exponent is infinite or meaningless; sqrt(eps) keeps it below B in Float32 too
    s_bound = B * (1 - sqrt(eps(FT)))
    g(s) = chernoff_g(s, exponent)
    s_lo = min(s_min, s_bound / 2)
    g_lo = g(s_lo)
    g_lo < L || return s_lo, B
    s_hi = min(gaussian_root_guess(s_lo, g_lo, L), s_bound)
    g_hi = g(s_hi)
    for _ = 1:max_steps
        if !isfinite(g_hi)
            s_hi = (s_lo + s_hi) / 2
        elseif g_hi < L
            s_hi == s_bound && return s_hi, B
            s_lo, g_lo = s_hi, g_hi
            s_hi = min(max(2 * s_hi, gaussian_root_guess(s_hi, g_hi, L)), s_bound)
        else
            break
        end
        g_hi = g(s_hi)
    end
    (isfinite(g_hi) && g_hi >= L) || return s_lo, B
    g0 = min(zero(g_lo), 2 * g_lo)
    # g increases on the bracket, so g - g0 >= g_lo - g0 > 0 there, up to rounding when g_lo is about 0. One log of the
    # ratio, the gap computed once: near the root the ratio is about 1, and its log is accurate to about eps, where
    # log(g - g0) - log(L - g0) would lose eps |log(L - g0)| to the cancellation.
    gap = L - g0
    log_gap(g_s) = log(max(g_s - g0, eps(L)) / gap)
    residual(s) = log_gap(g(s))
    # the coordinate is chosen once, by dispatch; both branches return FT, so the result stays type stable
    r_lo, r_hi = log_gap(g_lo), log_gap(g_hi)
    isfinite(B) && return brent_in_coordinate(BoundedCoordinate(B), residual, s_lo, s_hi, r_lo, r_hi, toll), B
    return brent_in_coordinate(UnboundedCoordinate(), residual, s_lo, s_hi, r_lo, r_hi, toll), B
end

# The coordinate u of Brent's method: u = log(s / (B - s)) below a finite bound B, u = log(s) without one.
struct BoundedCoordinate{T}
    B::T
end
struct UnboundedCoordinate end
to_u(c::BoundedCoordinate, s) = log(s / (c.B - s))
to_s(c::BoundedCoordinate, u) = c.B / (1 + exp(-u))
to_u(::UnboundedCoordinate, s) = log(s)
to_s(::UnboundedCoordinate, u) = exp(u)
# The root in s of residual(s), found in the coordinate u: a function of its own, compiled for each coordinate.
brent_in_coordinate(c, residual, s_lo, s_hi, r_lo, r_hi, toll) = to_s(c, brent_root(u -> residual(to_s(c, u)), to_u(c, s_lo), to_u(c, s_hi), r_lo, r_hi, toll))

# The optimum s* of a tail and the exponential moment bound of its exponent, plain numbers.
struct TailOptimum{FT}
    s::FT
    bound::FT
end
# The optimum s* of one tail (mul = 1 the upper one), a constant for every back-end: chernoff_optimum runs on the values
# (the exponent through v_value_mod), and ignore_derivatives_mod keeps Mooncake, ReverseDiff and Enzyme from
# differentiating the search (#64). The end of the range t(s*; θ) then has its exact first derivatives in θ: t'(s*) = 0
# (envelope theorem), so s* moving with θ would add nothing at first order; for the second ones see bound_at_optimum.
function chernoff_optimum_constant(Model, T, log_epss, s_min, toll, mul)
    s_opt, bound = chernoff_optimum_and_bound(TailExponent(Model, v_value_mod(T), mul), v_value_mod(log_epss), s_min, toll)
    # one float type: a Float32 model with a Float64 parameter has a Float64 optimum and a Float32 bound
    return TailOptimum(promote(ignore_derivatives_mod(s_opt), ignore_derivatives_mod(bound))...)
end
ChainRulesCore.@non_differentiable chernoff_optimum_constant(::Any, ::Any, ::Any, ::Any, ::Any, ::Any)

# The optimum of a tail at some parameters, kept by a pricing plan as the start of the search at others (D-028): with
# r(u) = log(g / L) in the coordinate u of Brent's method, |r| there and r'(u), NaN for an optimum that is an end of its interval and not a root.
struct KeptOptimum{FT}
    s::FT
    bound::FT
    residual::FT
    slope::FT
end
log_ratio_g(s, exponent, L) = log(max(chernoff_g(s, exponent), eps(L)) / L)
function kept_optimum(::Type{FT}, mul, optimum, Model, T, log_epss) where {FT}
    s, bound = convert(FT, optimum.s), convert(FT, optimum.bound)
    exponent, L = TailExponent(Model, v_value_mod(T), mul), convert(FT, -v_value_mod(log_epss))
    residual = convert(FT, abs(log_ratio_g(s, exponent, L)))
    # a root found by the search: r is of the order of its tolerance
    residual <= 16 * sqrt(eps(FT)) || return KeptOptimum(s, bound, residual, convert(FT, NaN))
    return KeptOptimum(s, bound, residual, isfinite(bound) ? search_slope(BoundedCoordinate(bound), s, exponent, L) : search_slope(UnboundedCoordinate(), s, exponent, L))
end
function search_slope(c, s::FT, exponent, L) where {FT}
    u, h = to_u(c, s), cbrt(eps(FT))
    return convert(FT, (log_ratio_g(to_s(c, u + h), exponent, L) - log_ratio_g(to_s(c, u - h), exponent, L)) / (2 * h))
end
# The optimum from a kept one, in 2-4 evaluations of the exponent instead of 7: a Newton step with the kept slope, then secant
# steps; the search of chernoff_optimum_and_bound where they do not converge. At the parameters of the kept optimum it is that one, bit for bit.
function chernoff_optimum_constant(Model, T, log_epss, s_min, toll, mul, kept::KeptOptimum)
    exponent, log_tail = TailExponent(Model, v_value_mod(T), mul), v_value_mod(log_epss)
    FT = typeof(s_min)
    B = convert(FT, exponential_moment_bound(exponent))
    s = isfinite(B) ? secant_root(BoundedCoordinate(B), BoundedCoordinate(convert(FT, kept.bound)), exponent, -log_tail, kept, toll, B) : secant_root(UnboundedCoordinate(), UnboundedCoordinate(), exponent, -log_tail, kept, toll, B)
    # nor below the lower end of the search, which keeps that end where the root is below it (long maturities, large volatilities)
    s >= min(s_min, B * (1 - sqrt(eps(FT))) / 2) || return chernoff_optimum_constant(Model, T, log_epss, s_min, toll, mul)
    return TailOptimum(promote(ignore_derivatives_mod(s), ignore_derivatives_mod(B))...)
end
ChainRulesCore.@non_differentiable chernoff_optimum_constant(::Any, ::Any, ::Any, ::Any, ::Any, ::Any, ::Any)
# The root, or NaN. A secant step errs by about the product of the last two (an eighth of toll for the models where g grows
# like exp(s²)), and an error toll in u moves the end of the range by its rounding.
function secant_root(c, c_kept, exponent, L, kept, toll, B::FT) where {FT}
    failed = convert(FT, NaN)
    (isfinite(B) == isfinite(kept.bound) && !isnan(kept.slope)) || return failed
    s = B == kept.bound ? convert(FT, kept.s) : to_s(c, to_u(c_kept, convert(FT, kept.s)))
    r = log_ratio_g(s, exponent, L)
    # the parameters of the kept optimum, or as good a root at others
    abs(r) <= max(convert(FT, kept.residual), toll) && return s
    # never at the bound, as in chernoff_optimum_and_bound
    u, u_max = to_u(c, s), isfinite(B) ? to_u(c, B * (1 - sqrt(eps(FT)))) : B
    step = -r / convert(FT, kept.slope)
    for _ = 1:6
        abs(step) < 1 || return failed
        u_new = u + step
        u_new < u_max || return failed
        r_new = log_ratio_g(to_s(c, u_new), exponent, L)
        abs(r_new) < abs(r) || return failed
        abs(r_new) <= toll && return convert(FT, to_s(c, u_new))
        new_step = -r_new * (u_new - u) / (r_new - r)
        8 * abs(new_step * step) <= toll && u_new + new_step < u_max && return convert(FT, to_s(c, u_new + new_step))
        u, r, step = u_new, r_new, new_step
    end
    return failed
end

# The end of the range on the side mul at the optimum s_opt of its tail, in the number type of the model: t at the s
# found, not κ'(s), which equals t(s*) at the optimum only and is not a bound elsewhere. mul = 1 is the upper tail: the
# bound on E[exp(s X)] limits how far X goes above driftT.
chernoff_extremum(Model, T, log_epss, optimum, mul, driftT) = @muladd driftT + mul * bound_at_optimum(driftT, optimum, TailExponent(Model, T, mul), log_epss)

# t at the optimum s*, which carries its first derivatives in the parameters, for the second derivatives of the end of the range:
# with s* constant they lack the term -(∂ₛ∂θ t)² / ∂²ₛ t. A calibration needs them (the implicit derivatives of the calibrated
# parameters): with few terms, where the price depends on the range, they were wrong by up to 7 times (FinancialCalibrator.jl#88). s* solves
# g(s; θ) = L, so ds* = -∂θ g / g'(s*): a Newton step from the root, whose value is zero. An error ε in ds* moves the second derivatives by
# ε² only, since t is stationary in s. driftT has the number type of the parameters: floats keep s*, whose derivatives a first
# derivative does not need. One level of dual numbers is enough, whatever differentiates the other.
bound_at_optimum(::AbstractFloat, optimum, exponent, log_epss) = compute_ts(optimum.s, exponent, log_epss)
function bound_at_optimum(_, optimum, exponent, log_epss)
    s, h, inverse_slope = polished_optimum(optimum, exponent, log_epss)
    # g as chernoff_g, with its derivatives
    κ_s = exponent(@muladd s + im * h)
    g = @muladd s * (FinancialFFT.imag(κ_s) / h) - FinancialFFT.real(κ_s)
    s_moving = @muladd s - (g + ignore_derivatives_mod(log_epss)) * inverse_slope
    return @muladd inv(s_moving) * (real_exponent(exponent, s_moving) - log_epss)
end
# The exponent at a real argument that carries derivatives. DualNumbers, HyperDualNumbers and TaylorSeries have numbers that are not Real: Heston,
# whose γ is imaginary there, takes them as complex ones, as the frequencies of the pricers.
real_exponent(exponent, s::Real) = exponent(s)
real_exponent(exponent, s) = FinancialFFT.real(exponent(s + im * 0.0))
# The root of g(s) = L nearer than the search leaves it, the complex step h of g there and 1 / g'(s): constants. The complex step of the search is
# long against the distance from the pole of g at the exponential moment bound when the optimum is close to it (NIG at T = 0.02: 1.5e-6 below,
# relative): there ∂²θ t and the term that s* adds are 4e7 and leave 1e2, and what is left of t'(s*) multiplies the second derivatives of the Newton
# step, about 1e5 and not those of s*. So h is cbrt(eps) of that distance at most, and s is brought to the root where it is not on it already;
# one more step follows in bound_at_optimum. Slope and value of g from g on both sides, at a thousandth of the distance: a step cbrt(eps) of it
# is within the rounding of s at T = 0.005, and sqrt(eps) of s below the noise of Heston's g, about 1e-8. Where s* is an end of its
# interval and not the root it does not move. Nor where the slope is only rounding, in Float32 mostly (resolved_step): the optimum of the search is kept,
# with the first derivatives of a constant optimum. A negative slope moved the range of a Heston model in Float32 by up to 1.6 times its width, with
# dual numbers only (#168).
function polished_optimum(optimum::TailOptimum{FT}, exponent, log_epss) where {FT}
    (; s, bound) = optimum
    L = -v_value_mod(log_epss)
    h, inverse_slope = complex_step(s, exponent), zero(FT)
    for _ = 1:5
        distance = min(s, bound - s)
        h = min(complex_step(s, exponent), cbrt(eps(FT)) * distance)
        g_lower, g_upper = chernoff_g(s - distance / 1024, exponent, h), chernoff_g(s + distance / 1024, exponent, h)
        residual = (g_lower + g_upper) / 2 - L
        inverse_slope = convert(FT, distance / 512 / (g_upper - g_lower))
        abs(residual) <= L / 16 && resolved_step(residual, inverse_slope, s, distance, L) || return optimum.s, h, zero(FT)
        abs(residual) <= 1024 * sqrt(eps(FT)) * L && break
        s = convert(FT, @muladd s - residual * inverse_slope)
    end
    # the step of bound_at_optimum, from g at s itself
    resolved_step(chernoff_g(s, exponent, h) - L, inverse_slope, s, min(s, bound - s), L) || return optimum.s, h, zero(FT)
    return s, h, inverse_slope
end
# Whether the slope of g is resolved and the Newton step short against the distance from the ends of the interval. g increases (κ is convex), with the
# slope 2L / s at the root for a Gaussian and more next to a pole: a quarter of that is the least accepted. On 4000 random parameters of each model
# in Float32 the gradients of the range are then off by more than 10% as rarely as with a constant optimum, and in the median 10 to 500 times closer.
resolved_step(residual, inverse_slope, s, distance, L) = 0 < inverse_slope <= 2 * s / L && 16 * abs(residual) * inverse_slope <= distance
ChainRulesCore.@non_differentiable polished_optimum(::Any, ::Any, ::Any)

function compute_chernoff_extrema_single(Model, T, log_epss, s_min, toll, mul, driftT)
    s_opt = chernoff_optimum_constant(Model, T, log_epss, s_min, toll, mul)
    return chernoff_extremum(Model, T, log_epss, s_opt, mul, driftT)
end

# The optima of the lower and of the upper tail, constants.
chernoff_optima(Model, T, log_epss, s_min, toll) = (chernoff_optimum_constant(Model, T, log_epss, s_min, toll, -1), chernoff_optimum_constant(Model, T, log_epss, s_min, toll, 1))
# The range at the optima of chernoff_optima: differentiable in the model, T and the drift, never through the search.
function chernoff_range(Model, T, drift, log_epss, s_minus, s_plus)
    driftT = drift - FinancialFFT.characteristic_exponent_i(1, Model, T)
    return chernoff_extremum(Model, T, log_epss, s_minus, -1, driftT), chernoff_extremum(Model, T, log_epss, s_plus, 1, driftT)
end

function compute_chernoff_extrema(Model, T, epss, drift, s_min = 1.0, toll = sqrt(eps(Float64)))
    log_epss = log(epss)
    s_minus, s_plus = chernoff_optima(Model, T, log_epss, s_min, toll)
    return chernoff_range(Model, T, drift, log_epss, s_minus, s_plus)
end

# Truncation range [a, b] of log(S_T / S0), for the COS methods and the FFT density: a tail probability of 1e-14 in
# Float64 on each side.
function compute_chernorff_limits(Model::FinancialMonteCarlo.BaseProcess, rT, dT, T)
    s_minus, s_plus, log_epss = chernorff_limits_optima(Model, rT, dT, T)
    return chernoff_range(Model, T, rT - dT, log_epss, s_minus, s_plus)
end
# The optima of the two tails of compute_chernorff_limits and the log of its tail probability, constants: CosMethod
# differentiates the range at them (#64), the densities keep the whole range constant.
function chernorff_limits_optima(Model, rT, dT, T)
    FT = float_type(rT - dT, T)
    # the tail is weighted by the scores in the derivatives of a constant range: the error of the second one in σ is
    # about 2500 ε (1e-14 in Float64, scaled by the machine epsilon of the other types)
    log_epss = log(scaled_tolerance(FT, 1e-14))
    s_minus, s_plus = chernoff_optima(Model, T, log_epss, one(FT), sqrt(eps(FT)))
    return s_minus, s_plus, ignore_derivatives_mod(log_epss)
end
