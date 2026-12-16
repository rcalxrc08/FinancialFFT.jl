# The series of a CPU smile at every strike j: Re[exp(i φ_j) Σ_k (c_re_k + i c_im_k) exp(i k θ_j)] (#118), φ = nothing for
# no rotation (COS). The recurrence of one strike is a chain of dependent FMAs, bound by their latency; four strikes in
# one loop over the coefficients (independent recurrences, NTuple lanes; how many: clenshaw_lanes, #120) cost about what one does: a VG Lewis loss 25%
# faster, Heston 18%. The lanes run the same operations as clenshaw_exp_sum, so the sums agree to rounding (bit-identical
# on Julia 1.13); four strikes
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
    return clenshaw_exp_sums_parts(c_re, c_im, θ, Val(clenshaw_lanes(T)))
end
# The strikes L at a time (#120): L independent recurrences per loop over the coefficients.
function clenshaw_exp_sums_parts(c_re::Vector{T}, c_im::Vector{T}, θ::Vector{T}, ::Val{L}) where {T <: Base.IEEEFloat, L}
    S_re, S_im = similar(θ), similar(θ)
    n = length(θ)
    j = 1
    @inbounds while L > 1 && j + L - 1 <= n
        lanes = ntuple(l -> clenshaw_lane_setup(θ[j+l-1]), Val(L))
        plain = map(first, lanes)
        if all(plain)
            clenshaw_store_lanes!(S_re, S_im, j, clenshaw_plain_lanes(c_re, c_im, lanes))
        elseif !any(plain)
            clenshaw_store_lanes!(S_re, S_im, j, clenshaw_reinsch_lanes(c_re, c_im, lanes))
        else
            for l = j:(j+L-1)
                S_re[l], S_im[l] = clenshaw_exp_sum(c_re, c_im, θ[l])
            end
        end
        j += L
    end
    @inbounds for l = j:n
        S_re[l], S_im[l] = clenshaw_exp_sum(c_re, c_im, θ[l])
    end
    return S_re, S_im
end
# The number of lanes for the element type T: the width of the SIMD registers in bytes over sizeof(T) (AVX2: 4 in Float64,
# 8 in Float32; AVX-512 and 128-bit NEON/SVE accordingly), from the preference `clenshaw_simd_bytes` when set, otherwise
# from the CPU running the code (HostCPUFeatures.register_size, a compile-time constant re-detected when the CPU changes),
# clamped to 1-16. Set it with Preferences.set_preferences!(FinancialFFT, "clenshaw_simd_bytes" => 64); it is read at
# compile time, so FinancialFFT recompiles after a change.
const CLENSHAW_SIMD_BYTES = Preferences.@load_preference("clenshaw_simd_bytes", nothing)
clenshaw_simd_bytes() = isnothing(CLENSHAW_SIMD_BYTES) ? Int(HostCPUFeatures.register_size()) : CLENSHAW_SIMD_BYTES
clenshaw_lanes(::Type{T}) where {T} = clamp(clenshaw_simd_bytes() ÷ sizeof(T), 1, 16)
# At load: a preference that puts the Float64 or Float32 lanes outside 1-16 is logged once (the count is clamped).
function check_clenshaw_simd_bytes()
    isnothing(CLENSHAW_SIMD_BYTES) && return nothing
    b = CLENSHAW_SIMD_BYTES
    (b ÷ 8 < 1 || b ÷ 4 > 16) && @info "FinancialFFT: clenshaw_simd_bytes = $b gives Float64/Float32 lanes outside 1-16; they are clamped (#120)."
    return nothing
end
# The constants of clenshaw_exp_sum for one lane: the form, sin θ, cos θ, σ and g of Reinsch's form.
@inline function clenshaw_lane_setup(θ)
    s_h, c_h = sincos_mod(θ / 2)
    c = (c_h - s_h) * (c_h + s_h)
    near_zero = c > 0
    return abs(c) <= 19 // 20, 2 * s_h * c_h, c, ifelse(near_zero, 1, -1), ifelse(near_zero, 2 * s_h^2, -2 * c_h^2)
end
@inline function clenshaw_store_lanes!(S_re, S_im, j, (r, i))
    @inbounds for l in eachindex(r)
        S_re[j+l-1], S_im[j+l-1] = r[l], i[l]
    end
    return nothing
end
function clenshaw_plain_lanes(c_re::Vector{T}, c_im, lanes::NTuple{L}) where {T, L}
    s, c = map(x -> x[2], lanes), map(x -> x[3], lanes)
    t = map(x -> 2 * x, c)
    z = ntuple(_ -> zero(T), Val(L))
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
function clenshaw_reinsch_lanes(c_re::Vector{T}, c_im, lanes::NTuple{L}) where {T, L}
    s, σ, g = map(x -> x[2], lanes), map(x -> x[4], lanes), map(x -> x[5], lanes)
    γ = map(x -> -2 * x, g)
    z = ntuple(_ -> zero(T), Val(L))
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
