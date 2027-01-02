# A surface outside SerialMode, every maturity in the same kernels (#92, D-043). On the device a kernel costs its launch, 10-30 μs, whatever it computes, and a
# loop over the maturities launched about 12 for each. On the CPU there is no launch to save, and the loop is faster: smile_prices of FinancialMonteCarlo.
#
# Every method prices a put with a series in the strike: with θ_j a multiple of the log-moneyness of the quote j,
#   p_j = f(S_j, …),   S_j = Re Σ_k C_k exp(i (k + δ) θ_j),   k = 0, …, N - 1,
# and N is different for each maturity. The terms of all the maturities are one flat list, in blocks of SERIES_BLOCK terms. The kernels:
# 1. the coefficient of every term, from the exponent;
# 2. the partial sum of every pair of a quote and a block of its maturity, by the recurrence of clenshaw.jl (not with one block for each maturity: kernel 3 does it);
# 3. the price of every quote.
# A recurrence runs its terms one after the other: without the blocks a series of 300,000 terms (Variance Gamma at a short maturity) took 40 ms.
# The reverse rule is one for the whole surface, with four kernels more.
# The Carr-Madan methods have no FFT here: their nodes are equally spaced too, so they are the same series. What the FFT saves is a sum for each strike, and a
# surface has tens of strikes at a maturity.

const SERIES_BLOCK = 1024
abstract type SurfaceSeries{kind} end
struct CosSurface{kind} <: SurfaceSeries{kind} end
# the methods on a line of the complex plane, whose nodes do not move with the parameters
abstract type LineSurface{kind} <: SurfaceSeries{kind} end
struct LewisSurface{kind} <: LineSurface{kind} end
struct CarrMadanSurface{kind} <: LineSurface{kind} end
surface_kind(::FinancialMonteCarlo.AbstractSurface{<:EuropeanOption}) = :vanilla
surface_kind(::FinancialMonteCarlo.AbstractSurface{<:BinaryEuropeanOption}) = :binary

# The numbers of a maturity in a kernel: T, x, W, start, df, forward (maturity_numbers), and where its terms, its quotes and its pairs start in the flat lists.
struct SurfaceMaturity{FT}
    T::FT
    x::FT
    W::FT
    start::FT
    df::FT
    forward::FT
    δ::FT
    α::FT # of CarrMadanMethod
    n_terms::Int32
    terms::Int32
    quotes::Int32
    blocks::Int32
    pairs::Int32
end
n_blocks(m::SurfaceMaturity) = cld(m.n_terms, SERIES_BLOCK % Int32)
# The maturity of the element i of a flat list: the last one that starts before it.
@inline function maturity_at(maturities, i, start::F) where {F}
    low, high = 1, length(maturities)
    while low < high
        middle = (low + high + 1) >>> 1
        after = @inbounds(start(maturities[middle])) < i
        low, high = ifelse(after, middle, low), ifelse(after, high, middle - 1)
    end
    return @inbounds maturities[low]
end

# --- CosMethod: W the width of the range, x the distance of the drift from its start, start = a + log(S0). k = 1, 2, …: the term 0 is cos_first_term.
# The coefficient c and the integral of the payoff are those of cos_payoff_sums.jl, c w = Re[C exp(i u l)] up to the factors of the strike.
@inline series_argument(::CosSurface, k, m) = (u = (k + 1) * (oftype(m.W, pi) / m.W); complex(zero(u), u))
@inline function series_coefficient(::CosSurface{kind}, ψ, z, m) where {kind}
    c, _ = cos_coefficient_and_slope(Val(kind), ψ, imag(z), m.x, m.W)
    return cos_series_coefficient(Val(kind), c, imag(z))
end
@inline cos_series_coefficient(::Val{:vanilla}, c, u) = complex(c, c / u)
@inline cos_series_coefficient(::Val{:binary}, c, u) = complex(zero(c), -c / u)
@inline quote_numbers(::CosSurface{kind}, K, m) where {kind} = cos_smile_strike(Val(kind), m.start - log(K), m.W)
@inline quote_angle(::CosSurface, (_, l), K, m) = l * (oftype(m.W, pi) / m.W)
@inline put_from_sum(::CosSurface{:vanilla}, (first_term, _, e_h, e_a), S, C, K, m) = @muladd first_term + e_a * C - e_h * S
@inline put_from_sum(::CosSurface{:binary}, (first_term,), S, _, K, m) = first_term + S

# --- LewisMethod and CarrMadanLewisMethod, on the line Re z = 1/2, and CarrMadanMethod, on Re z = 1 + α: W the spacing h of the nodes v = (k + δ) h and
# start = log(S0) + the drift less the exponent at 1, so that c = start - log(K) is all that the put over K df needs:
#   Lewis: 1 - e^(c/2) h/2π Σ,  Carr-Madan: 1 - e^(c + x) + e^((1+α) c) h/2π Σ, x the exponent at 1;  for a binary 1 minus the term of the sum.
@inline series_argument(::LewisSurface, k, m) = (v = (k + m.δ) * m.W; complex(oftype(v, 1 // 2), v))
@inline series_argument(::CarrMadanSurface, k, m) = (v = (k + m.δ) * m.W; complex(oftype(v, 1 + m.α), v))
@inline function series_coefficient(series::LineSurface, ψ, z, m)
    v = imag(z)
    s, co = sincos_lane(imag(ψ))
    # the node 0 counts once, the others for their opposite too
    w = ifelse(iszero(v), 1, 2) * exp_lane(real(ψ))
    return line_coefficient(series, w * co, w * s, v, m)
end
@inline line_coefficient(::LewisSurface{:vanilla}, re, im, v, m) = (d = inv(@muladd(v * v + 1 // 4)); complex(re * d, im * d))
@inline line_coefficient(::LewisSurface{:binary}, re, im, v, m) = over_point(re, im, oftype(v, 1 // 2), v)
@inline line_coefficient(::CarrMadanSurface{:binary}, re, im, v, m) = over_point(re, im, 1 + m.α, v)
@inline line_coefficient(::CarrMadanSurface{:vanilla}, re, im, v, m) = (c = over_point(re, im, 1 + m.α, v); over_point(real(c), imag(c), m.α, v))
# (re + i im) / (a + i v)
@inline over_point(re, im, a, v) = (d = inv(@muladd(a * a + v * v)); @muladd complex((re * a + im * v) * d, (im * a - re * v) * d))
@inline quote_numbers(series::LineSurface, K, m) = (c = m.start - log(K); (c, exp(line(series, m) * c) * m.W * oftype(c, invπ) / 2, growth(series, c, m)))
@inline line(::LewisSurface, m) = oftype(m.W, 1 // 2)
@inline line(::CarrMadanSurface, m) = 1 + m.α
@inline growth(::LineSurface, c, m) = zero(c)
@inline growth(::CarrMadanSurface{:vanilla}, c, m) = exp(c + m.x)
@inline quote_angle(::LineSurface, (c,), K, m) = c * m.W
@inline put_from_sum(series::LineSurface, (_, scale, growth), S, _, K, m) = @muladd sum_sign(series) * (scale * S) + (1 - growth)
@inline sum_sign(::LineSurface) = -1
@inline sum_sign(::CarrMadanSurface{:vanilla}) = 1

# --- the kernels

# 1. The coefficient of the term i of the list.
@inline function series_term(i, series, maturities, f::F, numbers) where {F}
    m = maturity_at(maturities, i, m -> m.terms)
    z = series_argument(series, i - m.terms - one(m.terms), m)
    return series_coefficient(series, exponent_at(f, z, numbers..., m.T), z, m)
end
# 2. S and Σ Re C_k over the block b = 0, 1, … of a maturity, and with Val(true) ∂S/∂θ: the recurrence of clenshaw.jl in Reinsch's form, times the phase of the
# first term of the block.
@inline function block_sums(coefficients, m, b, θ, slope::Val)
    k_0 = b * (SERIES_BLOCK % Int32)
    n = min(m.n_terms - k_0, SERIES_BLOCK % Int32)
    first_term = m.terms + k_0 + one(k_0)
    lane = clenshaw_lane_setup(θ)
    phase = k_0 + m.δ
    s, co = sincos_mod(phase * θ)
    S_re, S_im, total = reinsch_sum(k -> @inbounds(coefficients[first_term+k]), n, lane)
    return @muladd(co * S_re - s * S_im), total, angle_slope(slope, coefficients, first_term, n, lane, phase, s, co)
end
@inline angle_slope(::Val{false}, coefficients, first_term, n, lane, phase, s, co) = zero(s)
@inline function angle_slope(::Val{true}, coefficients, first_term, n, lane, phase, s, co)
    S_re, S_im, _ = reinsch_sum(k -> (c = @inbounds(coefficients[first_term+k]); (k + phase) * complex(-imag(c), real(c))), n, lane)
    return @muladd co * S_re - s * S_im
end
@inline @muladd function reinsch_sum(coefficient::F, n, (_, s, _, σ, g)) where {F}
    γ = -2 * g
    c_0 = coefficient(zero(n))
    b_re = d_re = b_im = d_im = total = zero(real(c_0) * s)
    k = n - one(n)
    while k > 0
        c = coefficient(k)
        d_re = real(c) + γ * b_re + σ * d_re
        b_re = d_re + σ * b_re
        d_im = imag(c) + γ * b_im + σ * d_im
        b_im = d_im + σ * b_im
        total += real(c)
        k -= one(k)
    end
    return real(c_0) + γ * b_re + σ * d_re + g * b_re - s * b_im, imag(c_0) + γ * b_im + σ * d_im + g * b_im + s * b_re, total + real(c_0)
end
# The pair i of the list: the blocks of the first quote of a maturity, then those of the second one.
@inline function pair_sums(i, series, maturities, coefficients, K, slope)
    m = maturity_at(maturities, i, m -> m.pairs)
    q, b = divrem(i - m.pairs - one(m.pairs), n_blocks(m))
    K_q = @inbounds K[m.quotes+q+one(q)]
    return block_sums(coefficients, m, b % Int32, quote_angle(series, quote_numbers(series, K_q, m), K_q, m), slope)
end
# The sums of a quote: from its pairs, or here where no maturity has more than one block.
@inline quote_sums(::Nothing, series, m, q, strike, coefficients, K, slope) = block_sums(coefficients, m, zero(m.n_terms), quote_angle(series, strike, K, m), slope)
@inline function quote_sums(partial, series, m, q, strike, coefficients, K, slope)
    n = n_blocks(m)
    first_pair = m.pairs + (q - one(q)) * n
    sums = @inbounds partial[first_pair+one(n)]
    for b = 2:n
        sums = map(+, sums, @inbounds partial[first_pair+b])
    end
    return sums
end
# 3. What is kept of the quote i for the reverse rule: its numbers, its sums and the price over its scale.
@inline function surface_quote(i, series, maturities, coefficients, partial, K, slope)
    m = maturity_at(maturities, i, m -> m.quotes)
    K_i = @inbounds K[i]
    strike = quote_numbers(series, K_i, m)
    S, C, dS = quote_sums(partial, series, m, i - m.quotes, strike, coefficients, K_i, slope)
    return strike, (S, C, dS), put_from_sum(series, strike, S, C, K_i, m)
end
@inline function surface_price(i, series, maturities, (_, _, put), K, is_call)
    m = maturity_at(maturities, i, m -> m.quotes)
    return price_from_put(series, put, @inbounds(K[i]), @inbounds(is_call[i]), m)
end
@inline price_from_put(::SurfaceSeries{:vanilla}, p, K, is_call, m) = vanilla_from_put(p, m.forward, m.df, K, is_call)
@inline price_from_put(::SurfaceSeries{:binary}, p, K, is_call, m) = binary_from_put(p, m.df, is_call)
@inline price_of_quote(i, series, maturities, coefficients, partial, K, is_call) = surface_price(i, series, maturities, surface_quote(i, series, maturities, coefficients, partial, K, Val(false)), K, is_call)

# A kernel over 1:n, written into an array of T on the device of K.
function surface_kernel(::Type{T}, f::F, n, K, args::Vararg{Any, N}) where {T, F, N}
    out = similar(K, T, n)
    out .= f.(Base.OneTo(n), args...)
    return out
end

# --- the prices

# The maturities of the kernels, from the numbers of each one: on the host, then one copy.
function surface_maturities(::Type{FT}, K, offsets, n_terms, line_constants, T, x, W, start, df, forward) where {FT}
    maturities = Vector{SurfaceMaturity{FT}}(undef, length(T))
    terms = blocks = pairs = zero(Int32)
    for i in eachindex(maturities)
        quotes = (offsets[i] - first(offsets)) % Int32
        m = SurfaceMaturity{FT}(T[i], x[i], W[i], start[i], df[i], forward[i], line_constants[i]..., n_terms[i], terms, quotes, blocks, pairs)
        maturities[i] = m
        terms += m.n_terms
        blocks += n_blocks(m)
        pairs += n_blocks(m) * ((offsets[i+1] - offsets[i]) % Int32)
    end
    return copyto!(similar(K, SurfaceMaturity{FT}, length(maturities)), maturities), (; terms, blocks, pairs, single = blocks == length(maturities))
end
function surface_coefficients(::Type{FT}, series, maturities, counts, f, numbers, K, slope) where {FT}
    coefficients = surface_kernel(Complex{FT}, series_term, counts.terms, K, Ref(series), Ref(maturities), Ref(f), Ref(numbers))
    partial = counts.single ? nothing : surface_kernel(NTuple{3, FT}, pair_sums, counts.pairs, K, Ref(series), Ref(maturities), Ref(coefficients), Ref(K), Ref(slope))
    return coefficients, partial
end
# The prices from the numbers of every maturity, the sizes (constants) and the numbers of the exponent: the function with the reverse rule.
function surface_prices(series, f, offsets, n_terms, line_constants, is_call, K, T, x, W, start, df, forward, numbers::Vararg{Number, N}) where {N}
    FT = promote_type(map(eltype, (K, T, x, W, start, df, forward))..., map(typeof, numbers)...)
    maturities, counts = surface_maturities(FT, K, offsets, n_terms, line_constants, T, x, W, start, df, forward)
    coefficients, partial = surface_coefficients(FT, series, maturities, counts, f, numbers, K, Val(false))
    return surface_kernel(FT, price_of_quote, length(K), K, Ref(series), Ref(maturities), Ref(coefficients), Ref(partial), Ref(K), Ref(is_call))
end

# --- the reverse rule

# The derivative of a price in its put over the scale: a binary call is the discount minus the put.
@inline put_scale(::SurfaceSeries{:vanilla}, K, is_call, m) = K * m.df
@inline put_scale(::SurfaceSeries{:binary}, K, is_call, m) = ifelse(is_call, -m.df, m.df)
# The derivatives of a put in start, W and x, with the coefficients constant
@inline function put_slopes(::CosSurface{kind}, (strike, (S, C, dS), put), K, m) where {kind}
    dS_dl = dS * (oftype(m.W, pi) / m.W)
    e_h, e_a = strike[3], strike[4]
    sums = complex(put - first(strike), cos_length_slope(Val(kind), e_h, e_a, C, dS_dl))
    a_K = m.start - log(K)
    return cos_start_cotangent(Val(kind), strike, sums, one(put), a_K, m.W), cos_width_cotangent(Val(kind), strike, sums, one(put), a_K, m.W), zero(put)
end
@inline cos_length_slope(::Val{:vanilla}, e_h, e_a, C, dS_dl) = @muladd -(e_h * dS_dl + e_a * C)
@inline cos_length_slope(::Val{:binary}, _, _, _, dS_dl) = dS_dl
# the spacing of the nodes is a constant
@inline put_slopes(series::LineSurface, ((_, scale, growth), (S, _, dS), _), K, m) = (sum_sign(series) * scale * @muladd(line(series, m) * S + m.W * dS) - growth, zero(S), -growth)

# The cotangents of ψ, x and W for a term, ȳ the cotangent of each put: the sum over the quotes of its maturity, then the exponent.
@inline function term_cotangents(i, series, maturities, quotes, K, is_call, ȳ, f::F, numbers) where {F}
    m = maturity_at(maturities, i, m -> m.terms)
    last_quote = quote_end(maturities, m, length(K))
    z = series_argument(series, i - m.terms - one(m.terms), m)
    partials = value_and_partials(f, z, numbers..., m.T)
    u = imag(z)
    sums = zero(z)
    for q = (m.quotes+one(m.quotes)):last_quote
        K_q = @inbounds K[q]
        sums += strike_cotangent(series, first(@inbounds quotes[q]), u, @inbounds(ȳ[q]) * put_scale(series, K_q, @inbounds(is_call[q]), m))
    end
    ψ̄, ū, x̄, W̄ = coefficient_cotangents(series, first(partials), sums, z, m)
    ū += imag(argument_cotangent(partials, ψ̄))
    return (number_cotangents(partials, ψ̄)..., x̄, W̄ + frequency_width(series, u, m) * ū)
end
# The maturities are in order: the quotes of one end where those of the next one start.
@inline quote_end(maturities, m, n_quotes) = m.quotes + quotes_of(maturities, m, n_quotes)
@inline function quotes_of(maturities, m, n_quotes)
    # the first maturity that starts after m
    low, high = 1, length(maturities) + 1
    while low < high
        middle = (low + high) >>> 1
        after = @inbounds(maturities[middle].quotes) > m.quotes
        low, high = ifelse(after, low, middle + 1), ifelse(after, middle, high)
    end
    stop = low > length(maturities) ? n_quotes % Int32 : @inbounds maturities[low].quotes
    return stop - m.quotes
end
@inline strike_cotangent(::CosSurface{kind}, strike, u, ȳ) where {kind} = cos_payoff_and_du(Val(kind), u, strike, ȳ)
@inline strike_cotangent(series::LineSurface, (c, scale), u, ȳ) = ((s, co) = sincos_lane(u * c); sum_sign(series) * ȳ * scale * complex(co, s))
@inline function coefficient_cotangents(::CosSurface{kind}, ψ, sums, z, m) where {kind}
    u = imag(z)
    coefficient = cos_coefficient_and_slope(Val(kind), ψ, u, m.x, m.W)
    x̄_W̄ = cos_term_numbers(coefficient, sums, u, m.W)
    return cos_exponent_cotangent(coefficient, sums), cos_frequency_cotangent(Val(kind), coefficient, sums, u, m.x), real(x̄_W̄), imag(x̄_W̄)
end
# S = Re Σ C exp(i v c) and dC = C dψ
@inline coefficient_cotangents(series::LineSurface, ψ, sums, z, m) = (o = zero(imag(z)); (conj(series_coefficient(series, ψ, z, m) * sums), o, o, o))
# ∂u/∂W
@inline frequency_width(::CosSurface, u, m) = -u / m.W
@inline frequency_width(::LineSurface, u, m) = zero(u)
# The sum of the terms of a block: all the blocks of a maturity are summed on the host.
@inline function block_total(i, maturities, terms)
    m = maturity_at(maturities, i, m -> m.blocks)
    first_term = m.terms + (i - m.blocks - one(m.blocks)) * (SERIES_BLOCK % Int32)
    total = @inbounds terms[first_term+1]
    for k = 2:min(m.terms + m.n_terms - first_term, SERIES_BLOCK % Int32)
        total = map(+, total, @inbounds terms[first_term+k])
    end
    return total
end
# The cotangents of start, W, x, df and forward for a maturity
@inline function maturity_cotangents(j, series, maturities, quotes, K, is_call, ȳ)
    m = @inbounds maturities[j]
    total = ntuple(_ -> zero(m.df), Val(5))
    for q = (m.quotes+one(m.quotes)):quote_end(maturities, m, length(K))
        total = map(+, total, quote_cotangents(series, @inbounds(quotes[q]), @inbounds(K[q]), @inbounds(is_call[q]), @inbounds(ȳ[q]), m))
    end
    return total
end
@inline function quote_cotangents(series, quote_, K, is_call, ȳ, m)
    dstart, dW, dx = put_slopes(series, quote_, K, m)
    p̄ = ȳ * put_scale(series, K, is_call, m)
    return (p̄ * dstart, p̄ * dW, p̄ * dx, ȳ * discount_slope(series, last(quote_), K, is_call), ȳ * forward_slope(series, is_call, m))
end
@inline discount_slope(::SurfaceSeries{:vanilla}, p, K, is_call) = K * (p - is_call)
@inline discount_slope(::SurfaceSeries{:binary}, p, K, is_call) = ifelse(is_call, 1 - p, p)
@inline forward_slope(::SurfaceSeries{:vanilla}, is_call, m) = oftype(m.df, is_call)
@inline forward_slope(::SurfaceSeries{:binary}, is_call, m) = zero(m.df)
@inline function strike_slope(i, series, maturities, quotes, K, is_call, ȳ)
    m = maturity_at(maturities, i, m -> m.quotes)
    K_i, quote_, call_i = @inbounds(K[i]), @inbounds(quotes[i]), @inbounds(is_call[i])
    dstart, _, _ = put_slopes(series, quote_, K_i, m)
    return @inbounds(ȳ[i]) * (scale_slope(series, last(quote_), call_i, m) - put_scale(series, K_i, call_i, m) * dstart / K_i)
end
@inline scale_slope(::SurfaceSeries{:vanilla}, p, is_call, m) = m.df * (p - is_call)
@inline scale_slope(::SurfaceSeries{:binary}, p, is_call, m) = zero(p)

function ChainRulesCore.rrule(::typeof(surface_prices), series, f::F, offsets, n_terms, line_constants, is_call, K, T, x, W, start, df, forward, numbers::Vararg{Number, N}) where {F, N}
    FT = promote_type(map(eltype, (K, T, x, W, start, df, forward))..., map(typeof, numbers)...)
    maturities, counts = surface_maturities(FT, K, offsets, n_terms, line_constants, T, x, W, start, df, forward)
    slope = Val(true)
    coefficients, partial = surface_coefficients(FT, series, maturities, counts, f, numbers, K, slope)
    Q = Base.promote_op(surface_quote, Int, typeof(series), Vector{SurfaceMaturity{FT}}, Vector{Complex{FT}}, Nothing, Vector{FT}, typeof(slope))
    quotes = surface_kernel(Q, surface_quote, length(K), K, Ref(series), Ref(maturities), Ref(coefficients), Ref(partial), Ref(K), Ref(slope))
    prices = surface_price.(Base.OneTo(length(K)), Ref(series), Ref(maturities), quotes, Ref(K), Ref(is_call))
    function surface_prices_pullback(ȳ_)
        ȳ = cotangent_like(K, ChainRulesCore.unthunk(ȳ_))
        terms = surface_kernel(NTuple{N + 3, FT}, term_cotangents, counts.terms, K, Ref(series), Ref(maturities), Ref(quotes), Ref(K), Ref(is_call), Ref(ȳ), Ref(f), Ref(numbers))
        of_blocks = Array(surface_kernel(NTuple{N + 3, FT}, block_total, counts.blocks, K, Ref(maturities), Ref(terms)))
        of_quotes = Array(surface_kernel(NTuple{5, FT}, maturity_cotangents, length(T), K, Ref(series), Ref(maturities), Ref(quotes), Ref(K), Ref(is_call), Ref(ȳ)))
        K̄ = surface_kernel(FT, strike_slope, length(K), K, Ref(series), Ref(maturities), Ref(quotes), Ref(K), Ref(is_call), Ref(ȳ))
        T̄, x̄, W̄ = zeros(FT, length(T)), [o[3] for o in of_quotes], [o[2] for o in of_quotes]
        block = 0
        for i in eachindex(T), _ = 1:cld(n_terms[i], SERIES_BLOCK)
            block += 1
            t, x_, w = of_blocks[block][N+1], of_blocks[block][N+2], of_blocks[block][N+3]
            T̄[i], x̄[i], W̄[i] = T̄[i] + t, x̄[i] + x_, W̄[i] + w
        end
        no = ChainRulesCore.NoTangent()
        return no, no, no, no, no, no, no, K̄, T̄, x̄, W̄, [o[1] for o in of_quotes], [o[4] for o in of_quotes], [o[5] for o in of_quotes], ntuple(k -> sum(o -> o[k], of_blocks), Val(N))...
    end
    return prices, surface_prices_pullback
end

# --- the sizes and the numbers of each maturity, on the host

# The numbers of a maturity: T, x, W, start, df and forward.
function maturity_numbers(::CosSurface, size, model, und, zero_rate, T)
    a, b, _ = cos_range_and_terms(size, model, und, zero_rate, (; T))
    rT, dT = FinancialMonteCarlo.integral(zero_rate.r, T), FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T)
    return T, rT - dT - characteristic_exponent_i(1, model, T) - a, b - a, a + log(und.S0), exp(-rT), und.S0 * exp(-dT)
end
function maturity_numbers(::LineSurface, size, model, und, zero_rate, T)
    rT, dT = FinancialMonteCarlo.integral(zero_rate.r, T), FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T)
    corr = characteristic_exponent_i(1, model, T)
    return T, corr, node_spacing(size), log(und.S0) + rT - dT - corr, exp(-rT), und.S0 * exp(-dT)
end
node_spacing(size::QuadratureGrid) = 2 * size.A / (size.N - 1)
node_spacing(size::FFTGrid) = size.A / 2^size.Npow
# The terms of a size
surface_terms(size) = size.N
surface_terms(size::QuadratureGrid) = cld(size.N, 2)
surface_terms(size::FFTGrid) = 2^size.Npow

surface_series(::CosMethod, surface) = CosSurface{surface_kind(surface)}()
surface_series(::Union{LewisMethod, CarrMadanLewisMethod}, surface) = LewisSurface{surface_kind(surface)}()
surface_series(::CarrMadanMethod, surface) = CarrMadanSurface{surface_kind(surface)}()

# The size of every maturity, as a smile of it has in the plan: the constants of the surface. The strikes may be on the device, where the extremes of all the
# maturities are one kernel.
surface_sizes(method::AbstractIntegrationMethod{<:FixedSize}, ::Type{FT}, structure, model, und, zero_rate, surface) where {FT} = fill(converted_size(FT, method.grid), length(surface.T))
function surface_sizes(method::AbstractIntegrationMethod{<:Tolerance}, ::Type{FT}, structure::Union{SizedMethods, Nothing}, model, und, zero_rate, surface) where {FT}
    ranges = strike_ranges(FinancialMonteCarlo.flatview(surface.K), FinancialMonteCarlo.maturity_offsets(surface.K))
    return [method_grid(size_of_smile(structure, FT, method, model, und, zero_rate, payoff_of_range(surface, T, collect(range)))) for (T, range) in zip(surface.T, ranges)]
end
size_of_smile(structure::SizedMethods, FT, args...) = planned_method(structure, args...)
# without a plan
size_of_smile(::Nothing, FT, args...) = sized_method(FT, args...)
converted_size(::Type, size) = size
converted_size(::Type{FT}, size::QuadratureGrid) where {FT} = QuadratureGrid(to_float_type(FT, size.A), size.N)
converted_size(::Type{FT}, size::FFTGrid) where {FT} = FFTGrid(to_float_type(FT, size.A), size.Npow)
strike_ranges(K, offsets) = Array(surface_kernel(NTuple{2, eltype(K)}, strike_range, length(offsets) - 1, K, Ref(K), Ref(copyto!(similar(K, Int32, length(offsets)), Int32.(offsets .- first(offsets))))))
@inline function strike_range(i, K, offsets)
    first_quote, last_quote = @inbounds(offsets[i]) + 1, @inbounds(offsets[i+1])
    low = high = @inbounds K[first_quote]
    for q = (first_quote+1):last_quote
        low, high = min(low, @inbounds(K[q])), max(high, @inbounds(K[q]))
    end
    return low, high
end
payoff_of_range(::FinancialMonteCarlo.AbstractSurface{<:EuropeanOption}, T, K) = EuropeanOptionSmile(T, K, fill(false, length(K)))
payoff_of_range(::FinancialMonteCarlo.AbstractSurface{<:BinaryEuropeanOption}, T, K) = BinaryEuropeanOptionSmile(T, K, fill(false, length(K)))
ChainRulesCore.@non_differentiable surface_sizes(::Any, ::Any, ::Any, ::Any, ::Any, ::Any, ::Any)
# The terms of each maturity, and its first node or term in units of the spacing with the damping of CarrMadanMethod.
first_node(::AbstractIntegrationMethod, size) = 0 // 1
first_node(::CosMethod, size) = 1 // 1
first_node(::LewisMethod, size) = isodd(size.N) ? 0 // 1 : 1 // 2
surface_damping(::AbstractIntegrationMethod, ::Type{FT}, model, T) where {FT} = zero(FT)
surface_damping(method::CarrMadanMethod, ::Type{FT}, model, T) where {FT} = carr_madan_damping(model, T, to_float_type(FT, method.α))
surface_constants(method, ::Type{FT}, model, sizes, T) where {FT} = (map(surface_terms, sizes), Tuple{FT, FT}[(first_node(method, size), surface_damping(method, FT, model, T_i)) for (size, T_i) in zip(sizes, T)])
ChainRulesCore.@non_differentiable surface_constants(::Any, ::Any, ::Any, ::Any, ::Any)

# The strikes and the flags of all the quotes, on the device of the mode, and where each maturity starts. The strikes have a rule: Zygote traces the nested
# vector of ArraysOfArrays, and its projection of a cotangent on it does not compile on the device (ArraysOfArrays 1.5).
surface_offsets(surface) = FinancialMonteCarlo.maturity_offsets(surface.K)
flat_calls(surface, mode) = FinancialMonteCarlo.to_mode(FinancialMonteCarlo.flatview(surface.isCall), mode)
flat_strikes(surface, mode) = FinancialMonteCarlo.to_mode(FinancialMonteCarlo.flatview(surface.K), mode)
ChainRulesCore.@non_differentiable surface_offsets(::Any)
ChainRulesCore.@non_differentiable flat_calls(::Any, ::Any)
function ChainRulesCore.rrule(::typeof(flat_strikes), surface, mode)
    offsets, strikes = surface_offsets(surface), FinancialMonteCarlo.flatview(surface.K)
    function flat_strikes_pullback(K̄_)
        # a vector for each maturity, on the device of the strikes of the surface; computed only for who asks for it
        by_maturity = ChainRulesCore.@thunk (K̄ = copyto!(similar(strikes), ChainRulesCore.unthunk(K̄_)); [K̄[(offsets[i]-first(offsets)+1):(offsets[i+1]-first(offsets))] for i = 1:(length(offsets)-1)])
        return ChainRulesCore.NoTangent(), ChainRulesCore.Tangent{typeof(surface)}(; K = by_maturity), ChainRulesCore.NoTangent()
    end
    return flat_strikes(surface, mode), flat_strikes_pullback
end

# --- the prices of a surface with a plan

# One maturity after the other on the CPU, and for what has no batch: a ControlVariate, the densities, and a model without a formula.
surface_price_of(::FinancialMonteCarlo.AbstractMode, model, und, zero_rate, method, structure, values, surface) = FinancialMonteCarlo.smile_prices(model, und, zero_rate, method, structure, values, surface, FinancialMonteCarlo.flatview(surface.K))
function surface_price_of(::FinancialMonteCarlo.CudaMode, model::Union{LevyFormula, MaturityFormula}, und, zero_rate, method::Union{CosMethod, LewisMethod, CarrMadanLewisMethod, CarrMadanMethod}, structure, values, surface)
    FT = plan_float_type(method, model, und, zero_rate, one(eltype(surface.T)))
    series = surface_series(method, surface)
    sizes = surface_sizes(method, FT, structure, model, und, zero_rate, surface)
    n_terms, line_constants = surface_constants(method, FT, model, sizes, surface.T)
    numbers = map((size, T) -> maturity_numbers(series, size, model, und, zero_rate, T), sizes, surface.T)
    column(k) = map(n -> n[k], numbers)
    return surface_prices(series, exponent_formula(model), surface_offsets(surface), n_terms, line_constants, flat_calls(surface, method.mode), flat_strikes(surface, method.mode), column(1), column(2), column(3), column(4), column(5), column(6), exponent_constants(model)...)
end
