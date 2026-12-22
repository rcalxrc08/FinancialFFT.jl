# The two sums over the terms that CosMethod needs outside SerialMode (GPU) besides phased_cos_sum (#155), each one reduction
# with a rule: the back-ends would push a dual number per argument through every term.

# Σ_k c_k w(u_k, l, h) of one option, with w the integral of the payoff of the put against cos(u (y - a)) on the part
# [h - l, h] of the range where it pays (src/05_methods/cos.jl):
#   vanilla: w (1 + u²) = e^(h - l) - e^h (cos(u l) - sin(u l) / u), the factor 1 + u² in c_k; binary: w = sin(u l) / u.
# At u = 0 the quotient is taken as zero: that term is outside the sum (l / W).
cos_payoff_sum(kind, c, u, l, h) = sum(cos_payoff_term.(Ref(kind), c, u, l, exp_or_zero(h), exp_or_zero(h - l)))
@inline function cos_payoff_term(::Val{:vanilla}, c, u, l, e_h, e_a)
    s, co = sincos_mod(u * l)
    return c * @muladd(e_a - e_h * (co - over_frequency(s, u)))
end
@inline cos_payoff_term(::Val{:binary}, c, u, l, _, _) = c * over_frequency(sin(u * l), u)
# Its partial derivatives in u and l; the one in h is the term itself (vanilla) or zero.
@inline function cos_payoff_term_du(::Val{:vanilla}, c, u, l, e_h, _)
    s, co = sincos_mod(u * l)
    return c * e_h * @muladd(l * s + over_frequency(l * co - over_frequency(s, u), u))
end
@inline function cos_payoff_term_du(::Val{:binary}, c, u, l, _, _)
    s, co = sincos_mod(u * l)
    return c * over_frequency(@muladd(l * co - over_frequency(s, u)), u)
end
@inline function cos_payoff_term_dl(::Val{:vanilla}, c, u, l, e_h, e_a)
    s, co = sincos_mod(u * l)
    return c * @muladd(e_h * (u * s + !is_first_term(u) * co) - e_a)
end
@inline cos_payoff_term_dl(::Val{:binary}, c, u, l, _, _) = c * (!is_first_term(u) * cos(u * l))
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
function ChainRulesCore.rrule(::typeof(cos_total), r, p)
    function cos_total_back(ȳ_)
        ȳ = cotangent_like(r, ChainRulesCore.unthunk(ȳ_))
        return ChainRulesCore.NoTangent(), (@. cos(p) * ȳ), (@. -r * sin(p) * ȳ)
    end
    return cos_total(r, p), cos_total_back
end
