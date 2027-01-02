# The sum of the Carr-Madan methods at any points k,
#   f(k) = Re Σ_j c_j exp(-i x_j k),  x_j = j A / N,  j = -(N - 1), …, N - 1,  c_{-j} = conj(c_j),
# by a non-uniform FFT of type 2 (Dutt and Rokhlin 1993, Greengard and Lee 2004), in three steps:
# 1. each c_j is divided by φ̂(θ_j), the transform of a Gaussian φ(d) = exp(-a d²) at the frequency θ_j = x_j h (gridding_weights);
# 2. an FFT of twice the length that the 2N - 1 terms need, 4N, gives the values g_l of that sum on the grid l h, h = π / (2A), which has the
#    period 2π N / A of f;
# 3. f(k) is the sum of the g_l near k with the weights φ(k / h - l) (grid_sum): by Poisson's formula this is f(k), but for the copies of φ̂ at
#    2π - θ_j >= 3π / 2 and for the g_l left out.
# With m points of the grid on each side of k the two errors are exp(-a m²) and exp(-π² / 2a) of the sum of the |c_j|: a = 3π / (4m) (Greengard and
# Lee) makes them exp(-2.36 m) and exp(-2.09 m), below rounding with m = 16 in Float64 and 8 in Float32. The second one is for the last
# frequency, where the integrands of a price have decayed. So the strikes cost no accuracy, where the six-point Lagrange
# interpolation of before (#39, #88) needed a grid 2 to 16 times larger than the integral itself.
# A Gaussian and not a kernel with a narrower support (Kaiser-Bessel, the exponential of a semicircle): it has no
# singularity at the end of its support, where a strike on the grid (the spot) would give NaN derivatives, its transform is closed, and its weights are
# the powers of one number.

# half of the width: even, for the blocks of four of grid_sum
gridding_half_width(::Type{FT}) where {FT} = 2 * ceil(Int, -2 * log(eps(FT)) / (3 * FT(pi)))
gridding_exponent(::Type{FT}) where {FT} = 3 * FT(pi) / (4 * gridding_half_width(FT))
# φ at the integer j
gridding_factor(::Type{FT}, j) where {FT} = exp(-gridding_exponent(FT) * j^2)
# 1 / φ̂(θ) = sqrt(a / π) exp(θ² / 4a), θ = x h
gridding_weight(x::FT, h::FT) where {FT} = (a = gridding_exponent(FT); sqrt(a / FT(pi)) * exp((x * h)^2 / (4 * a)))
ChainRulesCore.@non_differentiable gridding_exponent(::Any)
ChainRulesCore.@non_differentiable gridding_factor(::Any, ::Any)
# The coefficients c_0, …, c_{N-1} followed by the zeros of the longer transform, up to the 2N + 1 entries that brfft_mod(·, 4N) takes.
# Written into an array of its own: with vcat(c, zeros) Enzyme finds a constant array where it stores the active one, and asks for runtime activity.
gridding_padded(c) = copyto!(fill!(similar(c, 2 * length(c) + 1), gridding_zero(c)), c)
# On the host a loop: after copyto! the forward mode of Enzyme (0.13.247, 2027-01-02) no longer keeps the tangent of c alive, and a garbage collection may free it before
# the copy. The derivatives were then wrong without an error: about 1 in 150 when the collector ran all the time, and once on CI (#220).
function gridding_padded(c::Vector)
    n = length(c)
    padded = similar(c, 2 * n + 1)
    @inbounds @simd for j = 1:n
        padded[j] = c[j]
    end
    @inbounds @simd for j = (n+1):(2*n+1)
        padded[j] = gridding_zero(c)
    end
    return padded
end
gridding_zero(c) = zero(eltype(c))
function ChainRulesCore.rrule(::typeof(gridding_padded), c::AbstractVector)
    project_c = ChainRulesCore.ProjectTo(c)
    gridding_padded_pullback(ȳ) = ChainRulesCore.NoTangent(), project_c(ChainRulesCore.unthunk(ȳ)[1:length(c)])
    return gridding_padded(c), gridding_padded_pullback
end

# The point of the grid at the left of each s (a position in steps), and the 2m indices around it, from the right to the left, one row
# for each s, as one vector: Mooncake has a rule for the gather on the device for a vector of indices only (0.5.74). The grid is periodic: any s is
# on it.
wrapped_index(i, n) = 1 <= i <= n ? i : mod1(i, n)
function gridding_stencil(s, n, m)
    left = floor.(Int, v_value_mod.(s))
    # in steps from the first point, on its own: one division for each s
    first_index = mod.(left, n) .+ 1
    return left, vec(wrapped_index.(first_index .+ (m:-1:(1-m))', n))
end
ChainRulesCore.@non_differentiable gridding_stencil(::Any, ::Any, ::Any)

# Σ_l g_l φ(k / h - l) at the points k, a number or an array. With t the distance from the point at the left,
# φ(t - j) = exp(-a t²) exp(-a j²) r^j, r = exp(2a t): a polynomial in r whose coefficients are the values around k and constants, by Horner's
# scheme on all the points at once, four terms in a broadcast. Two exponentials for each point instead of 2m: 4 times faster on 100 strikes.
# One gather, whose pullback is a scatter: every back-end differentiates it, on the device too. The grid is a constant
# for differentiation.
@muladd gridding_block(top, r, g_2, g_3, g_4, φ_2, φ_3, φ_4) = ((top * r + φ_2 * g_2) * r + φ_3 * g_3) * r + φ_4 * g_4
gridding_horner(r, g_1, g_2, g_3, g_4, φ_1, φ_2, φ_3, φ_4) = gridding_block(φ_1 * g_1, r, g_2, g_3, g_4, φ_2, φ_3, φ_4)
gridding_horner(acc, r, g_1, g_2, g_3, g_4, φ_1, φ_2, φ_3, φ_4) = gridding_block(muladd(acc, r, φ_1 * g_1), r, g_2, g_3, g_4, φ_2, φ_3, φ_4)
@muladd function grid_sum_broadcast(g, h::FT, k::AbstractArray) where {FT}
    m, a = gridding_half_width(FT), gridding_exponent(FT)
    s = @. k / h
    left, indices = gridding_stencil(s, length(g), m)
    t = s .- left
    r = @. exp(2 * a * t)
    values = reshape(g[indices], (length(k), 2 * m))
    # the terms j, …, j - 3, after those above them. The first block starts from its own first term.
    block(j, acc...) = gridding_horner.(acc..., r, view(values, :, m + 1 - j), view(values, :, m + 2 - j), view(values, :, m + 3 - j), view(values, :, m + 4 - j), gridding_factor(FT, j), gridding_factor(FT, j - 1), gridding_factor(FT, j - 2), gridding_factor(FT, j - 3))
    acc = block(m)
    for j = (m-4):-4:(4-m)
        acc = block(j, acc)
    end
    # the polynomial started from r^(1 - m)
    return @. acc * exp(-a * t^2 - 2 * a * (m - 1) * t)
end
grid_sum(g, h, k::AbstractArray) = grid_sum_broadcast(g, h, k)
grid_sum(g, h, k::Number) = only(grid_sum(g, h, [k]))
# Plain numbers of the host, one point at a time: no matrix of the values around the points (5 MB for 10⁴ strikes), and three to five times
# faster. The same polynomial, as four in r⁴ side by side. Zygote and Mooncake differentiate the broadcast instead.
@inline wrapped_once(i, n) = i < 1 ? i + n : i > n ? i - n : i
@muladd function grid_sum(g::Vector{FT}, h::FT, k::Vector{FT}) where {FT <: Base.IEEEFloat}
    m, a, n = gridding_half_width(FT), gridding_exponent(FT), length(g)
    n >= m || return grid_sum_broadcast(g, h, k)
    factors = [gridding_factor(FT, j) for j = m:-1:(1-m)]
    sums = similar(k)
    @inbounds for i in eachindex(k)
        s = k[i] / h
        left = floor(Int, s)
        t = s - left
        r = exp(2 * a * t)
        r_4 = (r * r) * (r * r)
        right = mod(left, n) + 1 + m
        acc_1 = acc_2 = acc_3 = acc_4 = zero(FT)
        for j = 0:4:(2*m-4)
            acc_1 = acc_1 * r_4 + factors[j+1] * g[wrapped_once(right - j, n)]
            acc_2 = acc_2 * r_4 + factors[j+2] * g[wrapped_once(right - j - 1, n)]
            acc_3 = acc_3 * r_4 + factors[j+3] * g[wrapped_once(right - j - 2, n)]
            acc_4 = acc_4 * r_4 + factors[j+4] * g[wrapped_once(right - j - 3, n)]
        end
        sums[i] = (((acc_1 * r + acc_2) * r + acc_3) * r + acc_4) * exp(-a * t^2 - 2 * a * (m - 1) * t)
    end
    return sums
end
ChainRulesCore.rrule(config::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode}, ::typeof(grid_sum), g::Vector{FT}, h::FT, k::Vector{FT}) where {FT <: Base.IEEEFloat} = ChainRulesCore.rrule_via_ad(config, grid_sum_broadcast, g, h, k)

# One zero on the device, of the float type of a number: the extension of CUDA has the only method, for its grid_sum
# of a number. Declared here for the mark and for the list of src/01_hooks/constants.jl, which cannot name a function of an
# extension.
function zero_on_device end
ChainRulesCore.@non_differentiable zero_on_device(::Any)
