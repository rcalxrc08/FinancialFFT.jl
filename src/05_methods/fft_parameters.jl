# The parameters A and Npow of the Carr-Madan methods from a price tolerance ε (issue #41). Two errors, for N nodes of step
# dx = A / N, whose sum is exact at the strikes (gridding.jl, #165):
# - truncation: the integral stops at A, and the tail of the modulus of the integrand beyond it bounds the error. A_min is where the tail is ε / 2.
# - aliasing: by Poisson's formula the trapezoidal rule (#104) adds the copies of the transformed function at the multiples
#   of the period 2b = 2π / dx. The copies at ±2b give an error exp(γ s) G(k + s), s = ±2b, with G a price (call, binary, or the
#   forward minus the call) and γ its damping in the transform; weight 2 on them covers the further copies. Each side gets
#   ε / 4, from a closed form or from a Chernoff bound on G: the distance D_min, and b_min = D_min / 2.
# Then N = 2^Npow >= A_min b_min / π, and A = π N / b_min: the spare nodes go to A, which reduces the first error.

# Every quantity is in the float type FT of the model, the rates and the payoff (float_type), so that the parameters of a
# Float32 or BigFloat model come from computations in its type.

# Chernoff exponent of the copy at +b, in s = p - c - γ: G(k') <= P exp(Λ(p) - (p - c)(k' - drift)) with
# Λ(p) = Ψ_T(p) - p Ψ_T(1), so the copy is below ε for b >= t(s) = (Λ(s + c + γ) - (s + γ)(k_min - drift) - log(3ε / P)) / s.
struct AliasingExponent{M, TT, F}
    model::M
    T::TT
    shift::F # c + γ
    γ::F
    slope::F # k_min - drift
    corr::F  # Ψ_T(1)
end
(e::AliasingExponent)(s) = FinancialFFT.characteristic_exponent_i(s + e.shift, e.model, e.T) - (s + e.shift) * e.corr - (s + e.γ) * e.slope
exponential_moment_bound(e::AliasingExponent) = exponential_moment_bound(e.model, 1, e.T) - e.shift
complex_step(s, e::AliasingExponent) = complex_step(s, e.model)

# c, γ, k_min, drift, corr and log_epss of type FT
function aliasing_chernoff_bound(model, T, c, γ, k_min, drift, corr, log_epss)
    FT = typeof(log_epss)
    exponent = AliasingExponent(model, T, c + γ, γ, k_min - drift, corr)
    s_opt = chernoff_optimum(exponent, log_epss, one(FT) / 8, sqrt(eps(FT)))
    return compute_ts(s_opt, exponent, log_epss)
end

# The nodes of the integral of a modulus over the frequencies, scale / π ∫_A^∞ |ψ(v)| dv: uniform in log v (the trapezoidal rule, order du²), on [1e-3, 1e6].
fft_error_log_nodes(FT) = range(log(one(FT) / 1000), log(FT(10)^6), length = 2048)
frequency_bound_error(tolerance) = ArgumentError("a tolerance of $tolerance needs A > 1e6: the characteristic function decays too slowly")

# The truncation: E(A) = the sum of the terms of the integral at the nodes
# u >= A, a step function of A. Its smallest node whose tail sum is below ε, at least 1: exact at the resolution of the nodes
# (1% in A), and conservative (the node, not the step below it). The terms are summed from
# the largest frequency down and only as far as the sum reaches ε: the characteristic function is the cost, and half of the
# nodes or more are below A. Above A it has mostly vanished: a block of 16 nodes (a factor 1.17 in u) between two
# terms that cannot change the comparison with ε is skipped. Throws if the tail beyond 1e6 is not below it (tolerance: the one asked for, for the message).
# The terms are evaluated 16 at a time, the ends of the next 16 blocks or the nodes of one, in a loop that vectorizes if the modulus has no branch:
# this sum was 55-95% of the choice of a size, one exponent at a time.
function truncation_frequency_bound(modulus::M, scale::FT, ε::FT, tolerance) where {M, FT}
    log_u = fft_error_log_nodes(FT)
    n = length(log_u)
    # the trapezoidal rule in log u: weight du, halved at the last node (the first one is below 1, never reached)
    weight = scale * step(log_u) * invπ
    negligible = ε * eps(FT) / n
    ends, nodes = Vector{FT}(undef, 16), Vector{FT}(undef, 16)
    tail = zero(FT)
    i, term_i = n, zero(FT)
    for b = 0:(cld(n - searchsortedlast(log_u, 0), 16)-1)
        m = mod(b, 16) + 1
        if m == 1
            b == 0 && (term_i = only(trapezoid_terms!(view(nodes, 1:1), modulus, log_u, n, 1, weight / 2)))
            trapezoid_terms!(ends, modulus, log_u, i - 16, 16, weight)
        end
        term_j = ends[m]
        if !(term_i < negligible && term_j < negligible)
            trapezoid_terms!(nodes, modulus, log_u, i, 1, weight)
            nodes[1] = term_i
            for k = 1:16
                tail += nodes[k]
                # not tail > ε: a NaN term stops the sum too
                if !(tail <= ε)
                    i - k + 1 == n && throw(frequency_bound_error(tolerance))
                    return max(one(FT), exp(log_u[i-k+2]))
                end
            end
        end
        i, term_i = i - 16, term_j
    end
    return one(FT)
end
# The terms at the nodes i, i - stride, i - 2 stride, … (no smaller than the first node). @inline: a call would keep the loop scalar.
function trapezoid_terms!(terms, modulus::M, log_u, i, stride, weight) where {M}
    @inbounds @simd ivdep for k in eachindex(terms)
        u = exp_lane(log_u[max(i - stride * (k - 1), 1)])
        terms[k] = weight * u * @inline(modulus(u))
    end
    return terms
end

# A_min and b_min become constants for differentiation here: ReverseDiff tracks the Chernoff bound (it does not honor
# @ignore_derivatives) and would break the integer conversion of Npow, and Mooncake would differentiate A, adding the
# derivative of the price in A to the gradients.
function fft_grid_parameters(A_min, b_min, Npow_max, ε)
    A_min, b_min = ignore_derivatives_mod(A_min), ignore_derivatives_mod(b_min)
    Npow = max(3, ceil(Int, log2(A_min * b_min * invπ)))
    Npow > Npow_max && throw(ArgumentError("a tolerance of $ε needs 2^$Npow nodes, more than 2^$Npow_max"))
    # not pi * 2^Npow: an irrational times an integer is a Float64
    return FFTGrid(2^Npow * (pi / b_min), Npow)
end

# Strikes, maturity and market quantities of a payoff, without derivatives, and the tolerance, in the float type FT.
function fft_error_setup(model, und, zero_rate, opt, ε)
    T = v_value_mod(opt.T)
    S0 = v_value_mod(und.S0)
    rT = v_value_mod(FinancialMonteCarlo.integral(zero_rate.r, T))
    dT = v_value_mod(FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T))
    FT = float_type(S0, rT, dT, T)
    K = to_float_type.(FT, v_value_mod.(opt.K))
    corr = to_float_type(FT, v_value_mod(FinancialFFT.characteristic_exponent_i(1, model, T)))
    return FT, T, to_float_type(FT, S0), to_float_type(FT, rT), to_float_type(FT, dT), minimum(K), maximum(K), corr, to_float_type(FT, ε)
end

# The size of CarrMadanMethod(ε): A and Npow for the model and the strikes of opt.
function fixed_size(method::CarrMadanMethod{<:Tolerance}, model, und, zero_rate, opt)
    FT, T, S0, rT, dT, K_min, _, corr, ε = fft_error_setup(model, und, zero_rate, opt, method.grid.ε)
    drift = rT - dT
    F0 = S0 * exp(-dT)
    α_d = to_float_type(FT, v_value_mod(carr_madan_damping(model, T, to_float_type(FT, method.α))))
    k_min = log(K_min / S0)
    # |α + iv|² for a vanilla option, 1 for a binary (carr_madan_factor is identity or one)
    den = carr_madan_factor(opt)
    ψ = exponent_of_values(model, T)
    modulus(v) = exp_lane(real(ψ(complex(1 + α_d, v))) - (1 + α_d) * corr) / BranchFreeMath.sqrt(den(α_d^2 + v^2) * ((1 + α_d)^2 + v^2))
    # the price is F0 exp(-α (k - drift)) times the damped call, divided by K for a binary
    scale, P, c, γ = opt isa BinaryPayoff ? (F0 * exp(-α_d * (k_min - drift)) / K_min, exp(-rT), zero(FT), 1 + α_d) : (F0 * exp(-α_d * (k_min - drift)), F0, one(FT), α_d)
    # weight 2 on the copies at ±2b
    log_epss = log(ε / 8 / P)
    # copy at -2b: G <= P; copy at +2b: Chernoff
    b_min = max(-log_epss / γ, aliasing_chernoff_bound(model, T, c, γ, k_min, drift, corr, log_epss)) / 2
    return @set method.grid = fft_grid_parameters(truncation_frequency_bound(modulus, scale, ε / 2, ε), b_min, method.grid.size_max, ε)
end

# The Lewis integrand on the line 1/2 + iv, shared by CarrMadanLewisMethod(ε) and LewisMethod(ε): the price is
# scale / π ∫₀^∞ of it (up to terms that do not depend on the quadrature), so its modulus bounds the truncation, and the
# quantities of the aliasing bounds.
function lewis_error_setup(model, und, zero_rate, opt, ε)
    _, T, S0, rT, dT, K_min, K_max, corr, ε = fft_error_setup(model, und, zero_rate, opt, ε)
    drift = rT - dT
    correction = drift - corr
    den = lewis_denominator(opt)
    # |den(x)| = den(|x|) for both abs2 and identity
    ψ = exponent_of_values(model, T)
    modulus(v) = exp_lane(correction / 2 + real(ψ(complex(one(v) / 2, v)))) / den(BranchFreeMath.sqrt(1 // 4 + v^2))
    # the integral is exp(k / 2) times the binary, exp(-k / 2) (F0 - C) / S0 for a vanilla option
    scale = opt isa BinaryPayoff ? sqrt(S0 / K_min) * exp(-rT) : sqrt(S0 * K_max) * exp(-rT)
    return (; T, S0, rT, F0 = S0 * exp(-dT), K_min, K_max, corr, drift, ε, modulus, scale)
end

# The smallest log-strike distance at which a copy of the transformed price function, with weight w, is below ε / 4.
# - binary: exp(k / 2) times the binary; the copy at -L is below w exp(-rT) exp(-L / 2), the one at +L from a Chernoff
#   bound on the binary.
# - vanilla: exp(-k / 2) (F0 - C) / S0, with F0 - C below F0 and K exp(-rT): closed forms on both sides, no model.
function lewis_aliasing_distance(setup, model, opt, w)
    (; T, S0, rT, F0, K_min, K_max, corr, drift, ε) = setup
    if opt isa BinaryPayoff
        log_epss = log(ε / 4 / w / exp(-rT))
        return max(-2 * log_epss, aliasing_chernoff_bound(model, T, zero(ε), one(ε) / 2, log(K_min / S0), drift, corr, log_epss))
    end
    return 2 * log(4 * w * max(F0, K_max * exp(-rT)) / ε)
end

# The size of CarrMadanLewisMethod(ε): trapezoidal copies at ±2b, weight 2 (covering the further ones).
function fixed_size(method::CarrMadanLewisMethod{<:Tolerance}, model, und, zero_rate, opt)
    setup = lewis_error_setup(model, und, zero_rate, opt, method.grid.ε)
    b_min = lewis_aliasing_distance(setup, model, opt, 2 * one(setup.ε)) / 2
    return @set method.grid = fft_grid_parameters(truncation_frequency_bound(setup.modulus, setup.scale, setup.ε / 2, setup.ε), b_min, method.grid.size_max, setup.ε)
end
