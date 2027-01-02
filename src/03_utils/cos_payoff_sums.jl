# The sums over the terms of CosMethod outside SerialMode (GPU), for one option (#155) and for a smile (#160), with their rules: the
# back-ends would push a dual number per argument through every term.

# Σ_k c_k w(u_k, l, h) of one option, with w the integral of the payoff of the put against cos(u (y - a)) on the part
# [h - l, h] of the range where it pays (src/05_methods/cos.jl):
#   vanilla: w (1 + u²) = e^(h - l) - e^h (cos(u l) - sin(u l) / u), the factor 1 + u² in c_k; binary: w = sin(u l) / u.
# The frequencies are positive: the term u = 0 is cos_first_term.
cos_payoff_sum(kind, c, u, l, h) = sum(cos_payoff_term.(Ref(kind), c, u, l, exp_or_zero(h), exp_or_zero(h - l)))
@inline function cos_payoff_term(::Val{:vanilla}, c, u, l, e_h, e_a)
    s, co = sincos_lane(u * l)
    return c * @muladd(e_a - e_h * (co - s / u))
end
@inline cos_payoff_term(::Val{:binary}, c, u, l, _, _) = c * sin(u * l) / u
# Its partial derivatives in u and l; the one in h is the term itself (vanilla) or zero.
@inline function cos_payoff_term_du(::Val{:vanilla}, c, u, l, e_h, _)
    s, co = sincos_lane(u * l)
    return c * e_h * @muladd(l * s + (l * co - s / u) / u)
end
@inline function cos_payoff_term_du(::Val{:binary}, c, u, l, _, _)
    s, co = sincos_lane(u * l)
    return c * @muladd(l * co - s / u) / u
end
@inline function cos_payoff_term_dl(::Val{:vanilla}, c, u, l, e_h, e_a)
    s, co = sincos_lane(u * l)
    return c * @muladd(e_h * (u * s + co) - e_a)
end
@inline cos_payoff_term_dl(::Val{:binary}, c, u, l, _, _) = c * cos(u * l)
cos_payoff_sum_dh(::Val{:vanilla}, y) = y
cos_payoff_sum_dh(::Val{:binary}, y) = zero(y)
function ChainRulesCore.rrule(::typeof(cos_payoff_sum), kind, c, u, l, h)
    y = cos_payoff_sum(kind, c, u, l, h)
    function cos_payoff_sum_back(ȳ_)
        ȳ = ChainRulesCore.unthunk(ȳ_)
        e_h, e_a = exp_or_zero(h), exp_or_zero(h - l)
        c̄ = cos_payoff_term.(Ref(kind), ȳ, u, l, e_h, e_a)
        ū = cos_payoff_term_du.(Ref(kind), c .* ȳ, u, l, e_h, e_a)
        l̄ = sum(cos_payoff_term_dl.(Ref(kind), c, u, l, e_h, e_a)) * ȳ
        return ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(), c̄, ū, l̄, cos_payoff_sum_dh(kind, y) * ȳ
    end
    return y, cos_payoff_sum_back
end

# Σ_k r_k cos(p_k), left on the device as a vector of one element: a number would wait for the device.
cos_total(r, p) = mapreduce(real_part_polar, +, r, p; dims = 1)
real_part_polar(r, p) = r * cos(p)

# The reverse rule of cos_smile_put (src/05_methods/cos.jl), the put of every strike per unit of discounted strike: with the coefficients c_k and
# the integral w of the payoff of cos_payoff_sum it is f_j + Σ_k c_k w(u_k, l_j, h_j), f_j the first term. On the device a kernel costs its launch,
# 10-30 μs, whatever it computes, and Zygote on the broadcasts and the sums of cos_smile_put, each with a rule, launched 60 for the same (#160). Two
# passes over terms × strikes are enough, whatever the number of arguments, each one reduction of two sums.
# - over the terms: the price, and its derivative in l_j (the one in h_j is the sum itself for a vanilla, as every term has e^h);
# - over the strikes: Σ_j ȳ_j w and Σ_j ȳ_j ∂w/∂u, the cotangents of c_k and, times c_k, of u_k.
# Then one kernel for each array and one reduction for the numbers x and W: c = A cos φ, φ = u x + Im ψ, A ∝ exp(Re ψ) / W, and
# A ∝ 1 / (1 + u²) for a vanilla.
function cos_smile_put end
function ChainRulesCore.rrule(::typeof(cos_smile_put), kind::Val, ψ, u, x, a_K, W)
    coefficients = cos_coefficient_and_slope.(Ref(kind), ψ, u, x, W)
    strikes = cos_smile_strike.(Ref(kind), a_K, W)
    sums = lazy_sums(cos_payoff_and_dl, 1, Ref(kind), coefficients, u, reshape(strikes, 1, :))
    y = @. first(strikes) + FinancialFFT.real(sums)
    function cos_smile_put_back(ȳ_)
        ȳ = cotangent_like(a_K, ChainRulesCore.unthunk(ȳ_))
        term_sums = lazy_sums(cos_payoff_and_du, 2, Ref(kind), u, reshape(strikes, 1, :), reshape(ȳ, 1, :))
        ψ̄ = cos_exponent_cotangent.(coefficients, term_sums)
        ū = cos_frequency_cotangent.(Ref(kind), coefficients, term_sums, u, x)
        x̄_W̄ = lazy_total(cos_term_numbers, coefficients, term_sums, u, W)
        ā = cos_start_cotangent.(Ref(kind), strikes, sums, ȳ, a_K, W)
        W̄_strikes = lazy_total(cos_width_cotangent, Ref(kind), strikes, sums, ȳ, a_K, W)
        return ChainRulesCore.NoTangent(), ChainRulesCore.NoTangent(), ψ̄, ū, FinancialFFT.real(x̄_W̄), ā, FinancialFFT.imag(x̄_W̄) + W̄_strikes
    end
    return y, cos_smile_put_back
end
# f_j, l_j, e^h_j and e^(h_j - l_j); 1 and 0 in the place of the last two for a binary
function cos_smile_strike(kind, a_K, W)
    l, h = cos_payoff_length(a_K, W), cos_payoff_end(a_K, W)
    return cos_first_term(kind, l, h, W), l, cos_strike_factors(kind, l, h)...
end
cos_strike_factors(::Val{:vanilla}, l, h) = exp_or_zero(h), exp_or_zero(h - l)
cos_strike_factors(::Val{:binary}, l, _) = one(l), zero(l)
# c and ∂c/∂φ
@inline function cos_coefficient_and_slope(kind, ψ, u, x, W)
    s, co = sincos_lane(@muladd(u * x + FinancialFFT.imag(ψ)))
    amplitude = 2 * exp_lane(FinancialFFT.real(ψ)) / (W * cos_coefficient_denominator(kind, u))
    return amplitude * co, -amplitude * s
end
cos_coefficient_denominator(::Val{:vanilla}, u) = @muladd(1 + u * u)
cos_coefficient_denominator(::Val{:binary}, u) = one(u)
# c w and its derivative in l, ȳ w and its derivative in u, as complex numbers: as cos_payoff_term and its partial derivatives, with one sincos
@inline function cos_payoff_and_dl(::Val{:vanilla}, (c, _), u, (_, l, e_h, e_a))
    s, co = sincos_lane(u * l)
    return c * complex(@muladd(e_a - e_h * (co - s / u)), @muladd(e_h * (u * s + co) - e_a))
end
@inline function cos_payoff_and_dl(::Val{:binary}, (c, _), u, (_, l))
    s, co = sincos_lane(u * l)
    return c * complex(s / u, co)
end
@inline function cos_payoff_and_du(::Val{:vanilla}, u, (_, l, e_h, e_a), ȳ)
    s, co = sincos_lane(u * l)
    s_u = s / u
    return ȳ * complex(@muladd(e_a - e_h * (co - s_u)), e_h * @muladd(l * s + (l * co - s_u) / u))
end
@inline function cos_payoff_and_du(::Val{:binary}, u, (_, l), ȳ)
    s, co = sincos_lane(u * l)
    s_u = s / u
    return ȳ * complex(s_u, @muladd(l * co - s_u) / u)
end
cos_exponent_cotangent((c, dc), sums) = FinancialFFT.real(sums) * complex(c, dc)
cos_frequency_cotangent(kind, (c, dc), sums, u, x) = @muladd c * FinancialFFT.imag(sums) + FinancialFFT.real(sums) * (x * dc - c * cos_denominator_slope(kind, u))
cos_denominator_slope(::Val{:vanilla}, u) = 2 * u / @muladd(1 + u * u)
cos_denominator_slope(::Val{:binary}, u) = zero(u)
cos_term_numbers((c, dc), sums, u, W) = FinancialFFT.real(sums) * complex(u * dc, -c / W)
# The derivatives of the price of a strike in l and h, and those of l and h in a_K and W: l = -a_K inside the range, 0 below it and W above
# it; h = 0, or a_K + W for a range that ends before the strike.
cos_strike_slopes(::Val{:vanilla}, (_, _, e_h, e_a), sums, W) = FinancialFFT.imag(sums) + (1 - e_a) / W, FinancialFFT.real(sums) + (e_a - e_h) / W
cos_strike_slopes(::Val{:binary}, _, sums, W) = FinancialFFT.imag(sums) + inv(W), zero(W)
function cos_start_cotangent(kind, strike, sums, ȳ, a_K, W)
    dl, dh = cos_strike_slopes(kind, strike, sums, W)
    return ȳ * (ifelse(0 < -a_K < W, -dl, zero(dl)) + ifelse(a_K + W < 0, dh, zero(dh)))
end
function cos_width_cotangent(kind, strike, sums, ȳ, a_K, W)
    dl, dh = cos_strike_slopes(kind, strike, sums, W)
    return ȳ * (ifelse(-a_K < W, zero(dl), dl) + ifelse(a_K + W < 0, dh, zero(dh)) - first(strike) / W)
end
