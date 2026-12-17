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
        # a binding of its own: a closure over j, which the loop reassigns, would box it (allocations, dynamic types)
        j0 = j
        lanes = ntuple(l -> clenshaw_lane_setup(θ[j0+l-1]), Val(L))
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
# The number of lanes: 4 for every type and CPU (#120, D-019). Measured at 1, 2, 4, 8 and 16 lanes on Skylake (AVX2),
# Granite Rapids (AVX-512) and Neoverse N2 (Arm), Float64 and Float32: 4 was the fastest everywhere. The limit is the FMA
# latency times the FMAs in flight, not the SIMD width: the register width rule (bytes ÷ sizeof(T)) chose 8 lanes on
# AVX-512 (Heston Lewis loss 22% slower) and 2 on Arm (6% slower). benchmark/lanes.jl and the Lanes workflow re-measure.
clenshaw_lanes(::Type) = 4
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

# The real series Σ_k c_k cos(k θ_j) at many points (CosDensity, #123), the points L at a time as above. A real series has
# one chain of FMAs per point (a complex one two), so L = 8: FMA latency × FMAs per cycle ≈ 8 chains (D-020). Vectors of
# IEEE floats only; other number types one point at a time.
clenshaw_cos_sums(coefficients, θ) = map(θ_j -> clenshaw_cos_sum(coefficients, θ_j), θ)
clenshaw_cos_lanes(::Type) = 8
clenshaw_cos_sums(c::Vector{T}, θ::Vector{T}) where {T <: Base.IEEEFloat} = clenshaw_cos_sums(c, θ, Val(clenshaw_cos_lanes(T)))
function clenshaw_cos_sums(c::Vector{T}, θ::Vector{T}, ::Val{L}) where {T <: Base.IEEEFloat, L}
    out = similar(θ)
    j = clenshaw_cos_blocks!(out, c, θ, 1, Val(L))
    # the points left over, four at a time before one at a time (101 points: 12 × 8 + 4 + 1)
    if L > 4
        j = clenshaw_cos_blocks!(out, c, θ, j, Val(4))
    end
    @inbounds for l = j:lastindex(θ)
        out[l] = clenshaw_cos_sum(c, θ[l])
    end
    return out
end
# The points from j on, L at a time while L of them are left; returns the first point not written.
function clenshaw_cos_blocks!(out, c, θ, j, ::Val{L}) where {L}
    n = lastindex(θ)
    @inbounds while L > 1 && j + L - 1 <= n
        # a binding of its own: a closure over j, which the loop reassigns, would box it
        j0 = j
        lanes = ntuple(l -> clenshaw_lane_setup(θ[j0+l-1]), Val(L))
        plain = map(first, lanes)
        if all(plain)
            r = clenshaw_cos_plain_lanes(c, lanes)
            for l = 1:L
                out[j0+l-1] = r[l]
            end
        elseif !any(plain)
            r = clenshaw_cos_reinsch_lanes(c, lanes)
            for l = 1:L
                out[j0+l-1] = r[l]
            end
        else
            for l = j0:(j0+L-1)
                out[l] = clenshaw_cos_sum(c, θ[l])
            end
        end
        j += L
    end
    return j
end
function clenshaw_cos_plain_lanes(c::Vector{T}, lanes::NTuple{L}) where {T, L}
    cc = map(x -> x[3], lanes)
    t = map(x -> 2 * x, cc)
    b_1 = b_2 = ntuple(_ -> zero(T), Val(L))
    @inbounds for k = lastindex(c):-1:(firstindex(c)+1)
        c_k = c[k]
        b_1, b_2 = map((t_, b1, b2) -> @muladd(t_ * b1 + (c_k - b2)), t, b_1, b_2), b_1
    end
    return map((c_, b1, b2) -> @muladd(first(c) + c_ * b1 - b2), cc, b_1, b_2)
end
function clenshaw_cos_reinsch_lanes(c::Vector{T}, lanes::NTuple{L}) where {T, L}
    σ, g = map(x -> x[4], lanes), map(x -> x[5], lanes)
    γ = map(x -> -2 * x, g)
    b = d = ntuple(_ -> zero(T), Val(L))
    @inbounds for k = lastindex(c):-1:(firstindex(c)+1)
        c_k = c[k]
        d = map((γ_, b_, σ_, d_) -> @muladd(c_k + γ_ * b_ + σ_ * d_), γ, b, σ, d)
        b = map((d_, σ_, b_) -> @muladd(d_ + σ_ * b_), d, σ, b)
    end
    return map((γ_, b_, σ_, d_, g_) -> @muladd(first(c) + γ_ * b_ + σ_ * d_ + g_ * b_), γ, b, σ, d, g)
end
# Reverse rules: the per-point kernel clenshaw_cos_sum_pullback!, adding into the cotangent of the coefficients.
function clenshaw_cos_sums_pullback!(c̄, θ̄, c, θ, ȳ)
    for j in eachindex(θ)
        θ̄[j] += clenshaw_cos_sum_pullback!(c̄, c, θ[j], ȳ[j], Val(true))
    end
    return nothing
end
function ChainRulesCore.rrule(::typeof(clenshaw_cos_sums), c, θ)
    y = clenshaw_cos_sums(c, θ)
    function clenshaw_cos_sums_back(ȳ_)
        ȳ = ChainRulesCore.unthunk(ȳ_)
        T = float(promote_type(eltype(c), eltype(θ), eltype(ȳ)))
        c̄, θ̄ = zeros(T, length(c)), zeros(T, length(θ))
        clenshaw_cos_sums_pullback!(c̄, θ̄, c, θ, ȳ)
        return ChainRulesCore.NoTangent(), c̄, θ̄
    end
    return y, clenshaw_cos_sums_back
end
