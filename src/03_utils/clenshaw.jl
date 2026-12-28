# The coefficients of a series for the Clenshaw sums, without its tail of terms below floatmin / eps (subnormal or zero,
# as the decay of φ leaves most of a COS or Lewis grid in Float32): they add nothing above the rounding of the price, and
# each operation on a subnormal costs the CPU tens of times a normal one, in the recurrence too while it starts from them
# (#96: a Heston smile by COS 4 times slower in Float32 than in Float64). Copies (a view made the recurrence over 500 strikes up to 30% slower in Float64), once per series (not per strike); the
# index is computed on the values. CPU only: it reads the coefficients one by one.
# floatmin and eps of the type, not of the value: eps(v) is the spacing at v, subnormal for a small v (#96).
function clenshaw_significant(x)
    v = v_value_mod(x)
    return abs(v) >= floatmin(typeof(v)) / eps(typeof(v))
end
function clenshaw_trim(c_re, c_im)
    n = clenshaw_last_index(c_re, c_im)
    return c_re[firstindex(c_re):n], c_im[firstindex(c_im):n]
end
function clenshaw_trim(coefficients)
    n = clenshaw_last_index(coefficients, coefficients)
    return coefficients[firstindex(coefficients):n]
end
function clenshaw_last_index(c_re, c_im)
    @inbounds for k = lastindex(c_re):-1:(firstindex(c_re)+1)
        (clenshaw_significant(c_re[k]) || clenshaw_significant(c_im[k])) && return k
    end
    return firstindex(c_re)
end
ChainRulesCore.@non_differentiable clenshaw_last_index(::Any, ::Any)
# Σ_k (c_re_k + i c_im_k) exp(i k θ), k = 0, 1, …, as (real part, imaginary part), by the Clenshaw recurrence
# b_k = C_k + 2 cos(θ) b_{k+1} - b_{k+2}, S = b_0 - exp(-iθ) b_1. Near θ = 0 (or π) the b_k grow like the number of
# terms and S cancels, so there it runs in Reinsch's form, on d_k = b_k - σ b_{k+1} with σ = 1 (or -1), and with
# g = σ - cos(θ) = 2 sin²(θ/2) (or -2 cos²(θ/2)) computed without cancellation:
# d_k = C_k - 2 g b_{k+1} + σ d_{k+1}, b_k = d_k + σ b_{k+1}, S = d_0 + (g + i sin(θ)) b_1.
# Reinsch's form has a longer chain of dependent operations (about 1.8 times slower), hence the plain one for
# |cos(θ)| <= 0.95, where its error is that of a sum (COS, densities). On the coefficients of Lewis (θ = h c, close to 0)
# the plain one errs by up to 1e-7 near the money, Reinsch's by 1e-13.
# With Val(true) only the real part is returned: the imaginary recurrence still runs, since b_1 enters it.
# The loops are @inbounds (c_im has the indices of c_re, as clenshaw_trim returns them): a bounds check per term is a
# branch that Enzyme carries into its derivative, and removing them made Enzyme forward 10-35% faster on Heston and
# Variance Gamma smiles, and the prices themselves 4-7% (2026-12-03).
function clenshaw_exp_sum(c_re, c_im, θ, ::Val{only_real} = Val(false)) where {only_real}
    s_h, c_h = sincos_mod(θ / 2)
    s = 2 * s_h * c_h
    c = (c_h - s_h) * (c_h + s_h)
    zero_typed = zero_promoted(c, first(c_re), first(c_im))
    if abs(v_value_mod(c)) <= 19 // 20
        t = 2 * c
        b_1r = b_2r = b_1i = b_2i = zero_typed
        @inbounds for k = lastindex(c_re):-1:(firstindex(c_re)+1)
            b_1r, b_2r = @muladd(t * b_1r + (c_re[k] - b_2r)), b_1r
            b_1i, b_2i = @muladd(t * b_1i + (c_im[k] - b_2i)), b_1i
        end
        S_r = @muladd(first(c_re) + c * b_1r - b_2r - s * b_1i)
        only_real && return S_r
        return S_r, @muladd(first(c_im) + c * b_1i - b_2i + s * b_1r)
    end
    near_zero = v_value_mod(c) > 0
    σ = ifelse(near_zero, 1, -1)
    g = ifelse(near_zero, 2 * s_h^2, -2 * c_h^2)
    γ = -2 * g
    b_r = d_r = b_i = d_i = zero_typed
    @inbounds for k = lastindex(c_re):-1:(firstindex(c_re)+1)
        d_r = @muladd(c_re[k] + γ * b_r + σ * d_r)
        b_r = @muladd(d_r + σ * b_r)
        d_i = @muladd(c_im[k] + γ * b_i + σ * d_i)
        b_i = @muladd(d_i + σ * b_i)
    end
    S_r = @muladd(first(c_re) + γ * b_r + σ * d_r + g * b_r - s * b_i)
    only_real && return S_r
    return S_r, @muladd(first(c_im) + γ * b_i + σ * d_i + g * b_i + s * b_r)
end
# The same for real coefficients: Σ_k c_k cos(k θ).
function clenshaw_cos_sum(coefficients, θ)
    s_h, c_h = sincos_mod(θ / 2)
    c = (c_h - s_h) * (c_h + s_h)
    zero_typed = zero_promoted(c, first(coefficients))
    if abs(v_value_mod(c)) <= 19 // 20
        t = 2 * c
        b_1 = b_2 = zero_typed
        @inbounds for k = lastindex(coefficients):-1:(firstindex(coefficients)+1)
            b_1, b_2 = @muladd(t * b_1 + (coefficients[k] - b_2)), b_1
        end
        return @muladd(first(coefficients) + c * b_1 - b_2)
    end
    near_zero = v_value_mod(c) > 0
    σ = ifelse(near_zero, 1, -1)
    g = ifelse(near_zero, 2 * s_h^2, -2 * c_h^2)
    γ = -2 * g
    b = d = zero_typed
    @inbounds for k = lastindex(coefficients):-1:(firstindex(coefficients)+1)
        d = @muladd(coefficients[k] + γ * b + σ * d)
        b = @muladd(d + σ * b)
    end
    return @muladd(first(coefficients) + γ * b + σ * d + g * b)
end

# Reverse rules of the two recurrences (issue #47). Zygote differentiates the element reads of their loops by building a
# dense cotangent of the full length for each one, O(N²) per call; these rules are O(N), with one pass over k. With
# S = Σ_k c_k e^{ikθ} and cotangent (ā, b̄) on (Re S, Im S):
# - coefficients: c̄_re_k + i c̄_im_k = (ā + i b̄) e^{-ikθ};
# - θ: θ̄ = ā Re S' + b̄ Im S', S' = Σ_k i k c_k e^{ikθ}, so Re S' = -Σ_k k (c_re_k sin kθ + c_im_k cos kθ) and
#   Im S' = Σ_k k (c_re_k cos kθ - c_im_k sin kθ): plain sums, without the cancellation of the recurrence near θ = 0.
# cos kθ and sin kθ come by rotation, refreshed with an exact sincos every 32 terms. Zygote uses these rules, Mooncake
# the kernels below through rules of its own that add into its tangents (#111: deriving the recurrence, it pushed every
# term of every strike on its stacks; through @from_rrule, an array per strike); the other back-ends differentiate the
# loops in linear time.
clenshaw_cotangent(x) = ChainRulesCore.unthunk(x)
clenshaw_cotangent(::ChainRulesCore.AbstractZero) = false
# Real throughout: @muladd fuses the cotangents, the derivative sums (written d = d ± k * (…), which the macro fuses, unlike
# -= and +=) and the rotation, which can only reduce its drift between the refreshes (#72).
# The kernels write the cotangents of the coefficients into c̄_re, c̄_im (c̄), or add them there with Val(true), and return θ̄.
# eachindex checks once that the arrays match, so the loops need no other check of the bounds.
@inline clenshaw_store!(::Val{false}, c̄, i, x) = (@inbounds c̄[i] = x; nothing)
@inline clenshaw_store!(::Val{true}, c̄, i, x) = (@inbounds c̄[i] += x; nothing)
@muladd function clenshaw_exp_sum_pullback!(c̄_re, c̄_im, c_re, c_im, θ, ā, b̄, add::Val)
    n = length(c_re)
    T = float(promote_type(typeof(θ), eltype(c_re), typeof(ā)))
    s_1, c_1 = sincos(θ)
    co, si = one(T), zero(T)
    d_re = d_im = zero(T)
    @inbounds for (i, k) in zip(eachindex(c̄_re, c̄_im, c_re, c_im), 0:(n-1))
        if k % 32 == 0
            si, co = sincos(k * θ)
        end
        a_k, b_k = c_re[i], c_im[i]
        clenshaw_store!(add, c̄_re, i, ā * co + b̄ * si)
        clenshaw_store!(add, c̄_im, i, b̄ * co - ā * si)
        d_re = d_re - k * (a_k * si + b_k * co)
        d_im = d_im + k * (a_k * co - b_k * si)
        co, si = co * c_1 - si * s_1, si * c_1 + co * s_1
    end
    return ā * d_re + b̄ * d_im
end
function clenshaw_exp_sum_pullback(c_re, c_im, θ, ā, b̄)
    T = float(promote_type(typeof(θ), eltype(c_re), typeof(ā)))
    c̄_re, c̄_im = similar(c_re, T), similar(c_im, T)
    θ̄ = clenshaw_exp_sum_pullback!(c̄_re, c̄_im, c_re, c_im, θ, ā, b̄, Val(false))
    return c̄_re, c̄_im, θ̄
end
function ChainRulesCore.rrule(::typeof(clenshaw_exp_sum), c_re, c_im, θ, only::Val{only_real}) where {only_real}
    y = clenshaw_exp_sum(c_re, c_im, θ, only)
    function clenshaw_exp_sum_back(ȳ)
        ā, b̄ = only_real ? (clenshaw_cotangent(ȳ), false) : (clenshaw_cotangent(ȳ[1]), clenshaw_cotangent(ȳ[2]))
        c̄_re, c̄_im, θ̄ = clenshaw_exp_sum_pullback(c_re, c_im, θ, ā, b̄)
        return ChainRulesCore.NoTangent(), c̄_re, c̄_im, θ̄, ChainRulesCore.NoTangent()
    end
    return y, clenshaw_exp_sum_back
end
function ChainRulesCore.rrule(::typeof(clenshaw_exp_sum), c_re, c_im, θ)
    y, back = ChainRulesCore.rrule(clenshaw_exp_sum, c_re, c_im, θ, Val(false))
    return y, ȳ -> back(ȳ)[1:4]
end
# The real series of clenshaw_cos_sum, Re Σ c_k exp(i k θ) with real c_k (#74): the pullback of the complex one with
# c_im = 0 and b̄ = 0, without the terms that vanish there: c̄_k = ā cos kθ and θ̄ = -ā Σ k c_k sin kθ.
@muladd function clenshaw_cos_sum_pullback!(c̄, coefficients, θ, ā, add::Val)
    n = length(coefficients)
    T = float(promote_type(typeof(θ), eltype(coefficients), typeof(ā)))
    s_1, c_1 = sincos(θ)
    co, si = one(T), zero(T)
    d = zero(T)
    @inbounds for (i, k) in zip(eachindex(c̄, coefficients), 0:(n-1))
        if k % 32 == 0
            si, co = sincos(k * θ)
        end
        clenshaw_store!(add, c̄, i, ā * co)
        d = d - k * (coefficients[i] * si)
        co, si = co * c_1 - si * s_1, si * c_1 + co * s_1
    end
    return ā * d
end
function clenshaw_cos_sum_pullback(coefficients, θ, ā)
    c̄ = similar(coefficients, float(promote_type(typeof(θ), eltype(coefficients), typeof(ā))))
    θ̄ = clenshaw_cos_sum_pullback!(c̄, coefficients, θ, ā, Val(false))
    return c̄, θ̄
end
function ChainRulesCore.rrule(::typeof(clenshaw_cos_sum), coefficients, θ)
    y = clenshaw_cos_sum(coefficients, θ)
    function clenshaw_cos_sum_back(ȳ)
        ā = clenshaw_cotangent(ȳ)
        c̄, θ̄ = clenshaw_cos_sum_pullback(coefficients, θ, ā)
        return ChainRulesCore.NoTangent(), c̄, θ̄
    end
    return y, clenshaw_cos_sum_back
end
