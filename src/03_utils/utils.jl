
# Moves an array to the device of the mode: FinancialMonteCarlo.to_mode, whose CUDA extension makes CuArrays keeping the
# element type in an AbstractCudaMode.
adapt_array(x, mode) = FinancialMonteCarlo.to_mode(x, mode)
# The real floating-point type of the inputs, without their derivatives: grids, truncation ranges and the parameters of
# the methods are built in it, so that Float32 or BigFloat inputs are not promoted to Float64.
# Marked @non_differentiable and called without a closure, as the other constants of the methods: a
# ChainRulesCore.@ignore_derivatives block costs Zygote ~2.4 μs (0.7.20) for the closure it traces (#98).
float_type(x...) = float(promote_type(map(x_i -> typeof(v_value_mod(x_i)), x)...))
ChainRulesCore.@non_differentiable float_type(::Any...)
# The zero of the common type of x..., from their types, without arithmetic on the values. A Taylor series is the
# exception: its type says neither the order nor the JetSpace, so the TaylorSeries extension builds it from the values.
zero_promoted(x...) = zero_of_type(promote_type(map(typeof, x)...), x...)
zero_of_type(::Type{T}, x...) where {T} = zero(T)
# A parameter of a method (a constant for differentiation) in the floating-point type FT.
to_float_type(FT, x) = convert(FT, v_value_mod(x))
ChainRulesCore.@non_differentiable to_float_type(::Any, ::Any)
# Relative tolerance of a computation in FT that has 1e-14 in Float64: scaled by the machine epsilon.
scaled_tolerance(FT, toll) = FT(toll) * (eps(FT) / FT(eps(Float64)))

# FFTW transforms Float32 and Float64 only: the transforms of other floating-point types (BigFloat, Float16, DoubleFloats)
# are FFTA's, through the same AbstractFFTs functions and plans (fft, brfft, rfft, plan_brfft, …), on any length.

# The unnormalised inverse DFT y_j = Σ_k h_k exp(2πi jk / n) of the Hermitian vector h (h_{n-k} = conj(h_k)) given by
# its first n/2 + 1 entries x, which is real: brfft, which ignores the imaginary parts of x_0 and x_{n/2}. A function of
# its own, for the methods of the extensions of the AD back-ends (the CUDA one through brfft of CUFFT) and the rrule.
brfft_mod(x, n, region = 1) = brfft(x, n, region)

# An in-place FFT: FFTW's plan_fft! (CUFFT's on the device). FFTA has no in-place plans: for other floats its
# out-of-place plan, whose transform is copied into the argument. The AD element types keep the fft! of the extensions.
struct InPlaceFFTPlan{P}
    plan::P
end
Base.:*(p::InPlaceFFTPlan, x::AbstractArray) = copyto!(x, p.plan * x)
plan_fft_mod!(x::AbstractArray{<:Union{ComplexF32, ComplexF64}}, region...) = plan_fft!(x, region...)
plan_fft_mod!(x::AbstractArray{<:Complex{<:AbstractFloat}}, region...) = InPlaceFFTPlan(plan_fft(x, region...))
fft_mod!(x, region...) = fft!(x, region...)
fft_mod!(x::AbstractArray{<:Complex{<:AbstractFloat}}, region...) = plan_fft_mod!(x, region...) * x

# y = plan * x, written in y: FFTW's mul!; FFTA has no mul! for its real transforms, hence the copy of the product.
mul_mod!(y, plan, x) = copyto!(y, plan * x)
mul_mod!(y, plan::FFTW.FFTWPlan, x) = FFTW.mul!(y, plan, x)

# The adjoint of brfft_mod(·, n), for the derivatives ∂L/∂Re x + i ∂L/∂Im x of a real cotangent ȳ: the entries
# 1, …, n/2 - 1 of x stand for two entries of h, hence the weight 2; x_0 and x_{n/2} get the real values of rfft there,
# since their imaginary parts are ignored (an odd n has no x_{n/2}: the last weight is 2). The weights are a PatternVector,
# broadcast with the transform on the device too. A plan of rfft can be passed, to be reused.
function brfft_adjoint(ȳ, n, plan = plan_rfft(ȳ))
    r = plan * ȳ
    weights = ChainRulesCore.@ignore_derivatives iseven(n) ? PatternVector(length(r), PaddedFillPattern(Int8(1), Int8(2), Int8(1))) : PatternVector(length(r), InitialValuePattern(Int8(1), Int8(2)))
    return weights .* r
end
# Zygote (the rule of AbstractFFTs builds its weights on the CPU, which fails on the device).
function ChainRulesCore.rrule(::typeof(brfft_mod), x::AbstractVector, n::Integer)
    project_x = ChainRulesCore.ProjectTo(x)
    brfft_mod_pullback(ȳ) = ChainRulesCore.NoTangent(), project_x(brfft_adjoint(real(ChainRulesCore.unthunk(ȳ)), n)), ChainRulesCore.NoTangent()
    return brfft_mod(x, n), brfft_mod_pullback
end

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
@inline clenshaw_store!(::Val{false}, c̄, i, x) = (@inbounds c̄[i] = x; nothing)
@inline clenshaw_store!(::Val{true}, c̄, i, x) = (@inbounds c̄[i] += x; nothing)
@muladd function clenshaw_exp_sum_pullback!(c̄_re, c̄_im, c_re, c_im, θ, ā, b̄, add::Val)
    n = length(c_re)
    T = float(promote_type(typeof(θ), eltype(c_re), typeof(ā)))
    s_1, c_1 = sincos(θ)
    co, si = one(T), zero(T)
    d_re = d_im = zero(T)
    for (i, k) in zip(eachindex(c_re), 0:(n-1))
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
    for (i, k) in zip(eachindex(coefficients), 0:(n-1))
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
# The series of a CPU smile at every strike j: Re[exp(i φ_j) Σ_k (c_re_k + i c_im_k) exp(i k θ_j)] (#118), φ = nothing for
# no rotation (COS). The recurrence of one strike is a chain of dependent FMAs, bound by their latency; four strikes in
# one loop over the coefficients (independent recurrences, NTuple lanes) cost about what one does: a VG Lewis loss 25%
# faster, Heston 18%. The lanes run the same operations as clenshaw_exp_sum, so the sums are bit-identical; four strikes
# share a loop when they share its form (plain or Reinsch's), otherwise they run one at a time, as do the last n mod 4.
# Vectors of IEEE floats only (the primal of every reverse back-end); other number types run one strike at a time.
# Zygote and Mooncake use the reverse rules below, the per-strike pullback kernel adding into the cotangents.
function clenshaw_exp_sums(c_re, c_im, θ, φ)
    S_re, S_im = clenshaw_exp_sums_parts(c_re, c_im, θ)
    return clenshaw_rotate(S_re, S_im, φ)
end
clenshaw_rotate(S_re, _, ::Nothing) = S_re
clenshaw_rotate(S_re, S_im, φ) = map((r, i, p) -> ((s, co) = sincos_mod(p); co * r - s * i), S_re, S_im, φ)
function clenshaw_exp_sums_parts(c_re, c_im, θ)
    S = map(θ_j -> clenshaw_exp_sum(c_re, c_im, θ_j), θ)
    return first.(S), last.(S)
end
function clenshaw_exp_sums_parts(c_re::Vector{T}, c_im::Vector{T}, θ::Vector{T}) where {T <: Base.IEEEFloat}
    S_re, S_im = similar(θ), similar(θ)
    n = length(θ)
    j = 1
    @inbounds while j + 3 <= n
        lanes = map(clenshaw_lane_setup, (θ[j], θ[j+1], θ[j+2], θ[j+3]))
        plain = map(first, lanes)
        if all(plain)
            clenshaw_store_lanes!(S_re, S_im, j, clenshaw_plain_lanes(c_re, c_im, lanes))
        elseif !any(plain)
            clenshaw_store_lanes!(S_re, S_im, j, clenshaw_reinsch_lanes(c_re, c_im, lanes))
        else
            for l = j:(j+3)
                S_re[l], S_im[l] = clenshaw_exp_sum(c_re, c_im, θ[l])
            end
        end
        j += 4
    end
    @inbounds for l = j:n
        S_re[l], S_im[l] = clenshaw_exp_sum(c_re, c_im, θ[l])
    end
    return S_re, S_im
end
# The constants of clenshaw_exp_sum for one lane: the form, sin θ, cos θ, σ and g of Reinsch's form.
@inline function clenshaw_lane_setup(θ)
    s_h, c_h = sincos_mod(θ / 2)
    c = (c_h - s_h) * (c_h + s_h)
    near_zero = c > 0
    return abs(c) <= 19 // 20, 2 * s_h * c_h, c, ifelse(near_zero, 1, -1), ifelse(near_zero, 2 * s_h^2, -2 * c_h^2)
end
@inline function clenshaw_store_lanes!(S_re, S_im, j, (r, i))
    @inbounds for l = 1:4
        S_re[j+l-1], S_im[j+l-1] = r[l], i[l]
    end
    return nothing
end
function clenshaw_plain_lanes(c_re::Vector{T}, c_im, lanes) where {T}
    s, c = map(x -> x[2], lanes), map(x -> x[3], lanes)
    t = map(x -> 2 * x, c)
    z = ntuple(_ -> zero(T), Val(4))
    b_1r = b_2r = b_1i = b_2i = z
    @inbounds for k = lastindex(c_re):-1:(firstindex(c_re)+1)
        cr, ci = c_re[k], c_im[k]
        b_1r, b_2r = map((t_, b1, b2) -> @muladd(t_ * b1 + (cr - b2)), t, b_1r, b_2r), b_1r
        b_1i, b_2i = map((t_, b1, b2) -> @muladd(t_ * b1 + (ci - b2)), t, b_1i, b_2i), b_1i
    end
    S_r = map((c_, b1r, b2r, s_, b1i) -> @muladd(first(c_re) + c_ * b1r - b2r - s_ * b1i), c, b_1r, b_2r, s, b_1i)
    S_i = map((c_, b1i, b2i, s_, b1r) -> @muladd(first(c_im) + c_ * b1i - b2i + s_ * b1r), c, b_1i, b_2i, s, b_1r)
    return S_r, S_i
end
function clenshaw_reinsch_lanes(c_re::Vector{T}, c_im, lanes) where {T}
    s, σ, g = map(x -> x[2], lanes), map(x -> x[4], lanes), map(x -> x[5], lanes)
    γ = map(x -> -2 * x, g)
    z = ntuple(_ -> zero(T), Val(4))
    b_r = d_r = b_i = d_i = z
    @inbounds for k = lastindex(c_re):-1:(firstindex(c_re)+1)
        cr, ci = c_re[k], c_im[k]
        d_r = map((γ_, b_, σ_, d_) -> @muladd(cr + γ_ * b_ + σ_ * d_), γ, b_r, σ, d_r)
        b_r = map((d_, σ_, b_) -> @muladd(d_ + σ_ * b_), d_r, σ, b_r)
        d_i = map((γ_, b_, σ_, d_) -> @muladd(ci + γ_ * b_ + σ_ * d_), γ, b_i, σ, d_i)
        b_i = map((d_, σ_, b_) -> @muladd(d_ + σ_ * b_), d_i, σ, b_i)
    end
    S_r = map((γ_, br, σ_, dr, g_, s_, bi) -> @muladd(first(c_re) + γ_ * br + σ_ * dr + g_ * br - s_ * bi), γ, b_r, σ, d_r, g, s, b_i)
    S_i = map((γ_, bi, σ_, di, g_, s_, br) -> @muladd(first(c_im) + γ_ * bi + σ_ * di + g_ * bi + s_ * br), γ, b_i, σ, d_i, g, s, b_r)
    return S_r, S_i
end
# Reverse rules (#118): the cotangent ȳ_j of strike j is (cos φ_j ȳ_j, -sin φ_j ȳ_j) on (Re S_j, Im S_j), which the
# per-strike kernel turns into the cotangents of the coefficients (added) and θ̄_j; φ̄_j = -ȳ_j (sin φ_j Re S_j + cos φ_j Im S_j).
clenshaw_rotation(::Nothing, _) = (false, true)
clenshaw_rotation(φ, j) = sincos_mod(φ[j])
clenshaw_add_phase!(::Nothing, _, _) = nothing
clenshaw_add_phase!(φ̄, j, x) = (φ̄[j] += x; nothing)
function clenshaw_exp_sums_pullback!(c̄_re, c̄_im, θ̄, φ̄, c_re, c_im, θ, φ, S_re, S_im, ȳ)
    for j in eachindex(θ)
        s, co = clenshaw_rotation(φ, j)
        θ̄[j] += clenshaw_exp_sum_pullback!(c̄_re, c̄_im, c_re, c_im, θ[j], co * ȳ[j], -s * ȳ[j], Val(true))
        clenshaw_add_phase!(φ̄, j, -ȳ[j] * (s * S_re[j] + co * S_im[j]))
    end
    return nothing
end
function ChainRulesCore.rrule(::typeof(clenshaw_exp_sums), c_re, c_im, θ, φ)
    S_re, S_im = clenshaw_exp_sums_parts(c_re, c_im, θ)
    y = clenshaw_rotate(S_re, S_im, φ)
    function clenshaw_exp_sums_back(ȳ_)
        ȳ = ChainRulesCore.unthunk(ȳ_)
        T = float(promote_type(eltype(c_re), eltype(θ), eltype(ȳ)))
        c̄_re, c̄_im, θ̄ = zeros(T, length(c_re)), zeros(T, length(c_im)), zeros(T, length(θ))
        φ̄ = isnothing(φ) ? nothing : zeros(T, length(φ))
        clenshaw_exp_sums_pullback!(c̄_re, c̄_im, θ̄, φ̄, c_re, c_im, θ, φ, S_re, S_im, ȳ)
        return ChainRulesCore.NoTangent(), c̄_re, c̄_im, θ̄, isnothing(φ̄) ? ChainRulesCore.NoTangent() : φ̄
    end
    return y, clenshaw_exp_sums_back
end
# Sum over the first dimension: a number for a vector, one value per strike (column) for a matrix.
column_sums(terms::AbstractVector) = sum(terms)
column_sums(terms::AbstractMatrix) = vec(sum(terms; dims = 1))
# Σ_j coefficient_j cos(u_j x + phase_j) for each x (a number or a vector, one per strike), as one broadcast over terms and
# strikes: the series of COS and of Lewis smiles outside SerialMode, where the coefficients cannot be indexed (GPU).
# transpose(x) puts one strike per column (lazily; a number stays a number): the exponent does not depend on the strike.
phased_cos_sum(coefficient, phase, u, x) = column_sums(@. coefficient * cos(u * $transpose(x) + phase))
# Reverse rule of the smile series (#107). Zygote differentiates the broadcast over terms × strikes with dual numbers of
# four partials, one per argument, and reduces them: 11-13 times the price of a GPU smile in Float32. With θ = u xᵀ + phase
# and the cotangent ȳ of the strikes, the derivatives are reductions of two fused broadcasts, one of cos θ and one of
# coefficient sin θ ȳ (the forward one is the price itself):
#   c̄_j = Σ_k cos θ_jk ȳ_k, phasē_j = -Σ_k c_j sin θ_jk ȳ_k, x̄_k = -Σ_j u_j c_j sin θ_jk ȳ_k, ū_j = -Σ_k x_k c_j sin θ_jk ȳ_k
# (ū as a thunk: the frequencies are constants in every caller). Matrix products in place of the broadcast (the strike
# enters x additively) were slower on the GPU, where the fused broadcast is cheaper than a 101 × 4001 gemv.
function ChainRulesCore.rrule(::typeof(phased_cos_sum), coefficient, phase, u, x::AbstractVector)
    y = phased_cos_sum(coefficient, phase, u, x)
    function phased_cos_sum_back(ȳ_)
        ȳ = transpose(cotangent_like(x, ChainRulesCore.unthunk(ȳ_)))
        θ = @muladd @. u * $transpose(x) + phase
        c̄ = vec(sum(@. cos(θ) * ȳ; dims = 2))
        S = @. coefficient * sin(θ) * ȳ
        phasē = -vec(sum(S; dims = 2))
        x̄ = -vec(sum(u .* S; dims = 1))
        ū = ChainRulesCore.@thunk(-vec(sum(S .* transpose(x); dims = 2)))
        return ChainRulesCore.NoTangent(), c̄, phasē, ū, x̄
    end
    return y, phased_cos_sum_back
end
# A cotangent on the device of x: the reverse rule of sum gives a lazy vector (FillArrays, PatternVectors) that a device
# kernel cannot read.
cotangent_like(_, ȳ) = ȳ
cotangent_like(x::AbstractVector, ȳ::AbstractVector) = typeof(ȳ) <: typeof(similar(x, eltype(ȳ))) ? ȳ : copyto!(similar(x, eltype(ȳ)), collect(ȳ))

# Lagrange polynomial through the nodes -2, …, 3 at t in [0, 1]: interpolation of order h⁶ on a uniform grid of step h.
# The six terms are paired around t = 1/2, where the products of t + 2, …, t - 3 are symmetric.
@muladd function lagrange_quintic(t, v_m2, v_m1, v_0, v_1, v_2, v_3)
    tp2, tp1, tm1, tm2, tm3 = t + 2, t + 1, t - 1, t - 2, t - 3
    a, b, c = t * tm1, tp2 * tm3, tp1 * tm2
    return b * c * (t * v_1 - tm1 * v_0) / 12 + a * b * (tm2 * v_m1 - tp1 * v_2) / 24 + a * c * (tp2 * v_3 - tm3 * v_m2) / 120
end
# Node at the left of s (a position in steps from the first node, 0-based), moved inwards within three nodes of the ends,
# so that the six nodes of the stencil exist.
lagrange_stencil(s, n) = clamp(floor(Int, v_value_mod(s)), 2, n - 4)
# The stencils of an array of points: the left nodes and their five neighbours, as six index arrays.
function lagrange_stencils(s::AbstractArray, n)
    idx = lagrange_stencil.(s, n)
    return idx, idx .- 1, idx .+ 1, idx .+ 2, idx .+ 3, idx .+ 4
end
ChainRulesCore.@non_differentiable lagrange_stencil(::Any, ::Any)
ChainRulesCore.@non_differentiable lagrange_stencils(::Any, ::Any)

# Values v on the uniform grid x0 + h j, j = 0, …, length(v) - 1, interpolated at k, a number or an array, from the six
# nodes around each point. Gathers only, whose pullback is a scatter: every back-end differentiates it, on the device
# too. The grid is a constant for differentiation. The node i (0-based) is v[i + 1].
function grid_interpolate(v, x0, h, k::Number)
    s = (k - x0) / h
    i = lagrange_stencil(s, length(v))
    return lagrange_quintic(s - i, v[i-1], v[i], v[i+1], v[i+2], v[i+3], v[i+4])
end
function grid_interpolate(v, x0, h, k::AbstractArray)
    s = @. (k - x0) / h
    i, i_m1, i_1, i_2, i_3, i_4 = lagrange_stencils(s, length(v))
    return lagrange_quintic.(s .- i, v[i_m1], v[i], v[i_1], v[i_2], v[i_3], v[i_4])
end
const VanillaPayoff = Union{EuropeanOption, EuropeanOptionSmile}
const BinaryPayoff = Union{BinaryEuropeanOption, BinaryEuropeanOptionSmile}
const SmilePayoff = Union{EuropeanOptionSmile, BinaryEuropeanOptionSmile}
const FourierPayoff = Union{VanillaPayoff, BinaryPayoff}
function call_to_put(C, S0_adj, df, opt::EuropeanOption)
    adj = @muladd opt.K * df - S0_adj
    return ifelse(opt.isCall, C, C + adj)
end

function call_to_put(C, S0_adj, df, opt::EuropeanOptionSmile)
    return @. ifelse(opt.isCall, C, C - S0_adj + opt.K * df)
end

function call_to_put(C, _, df, opt::BinaryEuropeanOption)
    return ifelse(opt.isCall, C, df - C)
end

function call_to_put(C, _, df, opt::BinaryEuropeanOptionSmile)
    return @. ifelse(opt.isCall, C, df - C)
end

# Put to call by parity, for the methods that price the put (COS and the density methods).
put_to_option(P, S0_adj, df, opt::VanillaPayoff) = @. ifelse(opt.isCall, P + S0_adj - opt.K * df, P)
put_to_option(P, _, df, opt::BinaryPayoff) = @. ifelse(opt.isCall, df - P, P)

# Prices computed per unit of strike: vanilla options are scaled by the strike, binaries are not.
adjust_price_adimensional(p, opt::EuropeanOption) = opt.K * p
adjust_price_adimensional(p, opt::EuropeanOptionSmile) = opt.K .* p
adjust_price_adimensional(V, ::BinaryPayoff) = V
