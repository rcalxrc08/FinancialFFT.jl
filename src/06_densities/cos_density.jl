"""
    CosDensityMethod(N = 128, M = 2^10; mode = SerialMode())

Density of the log-return expanded on `N + 1` cosine terms (Fang & Oosterlee, 2008) on the range of `CosMethod`, see
[`density`](@ref). As a pricer, it integrates the payoff against that density by Simpson's rule on `M` intervals of
log-moneyness. Like `CosMethod`, it prices the put, whose integration domain ends at the strike, so that the kink of
the payoff is an endpoint, and recovers the call by parity. Supports `EuropeanOption`, `BinaryEuropeanOption` and
their smiles.

# Arguments
- `N`: number of cosine terms of the density (`N > 2`).
- `M`: number of Simpson intervals for each strike (even, `M > 2`); the density does not use it.
- `mode` (keyword): the execution mode, `FinancialMonteCarlo.SerialMode()` (default) or `FinancialMonteCarlo.CudaMode()` with CUDA.jl loaded; `FinancialMonteCarlo.with_mode(method, mode)` changes it.
"""
struct CosDensityMethod{num_1 <: Integer, num_2 <: Integer, modeType <: FinancialMonteCarlo.AbstractMode} <: AbstractDensityMethod
    N::num_1
    M::num_2
    mode::modeType
    function CosDensityMethod(N::num_1, M::num_2, mode::modeType) where {num_1 <: Integer, num_2 <: Integer, modeType <: FinancialMonteCarlo.AbstractMode}
        check_density_method(N, M)
        return new{num_1, num_2, modeType}(N, M, mode)
    end
end
CosDensityMethod(N::Integer = 128, M::Integer = 2^10; mode::FinancialMonteCarlo.AbstractMode = FinancialMonteCarlo.SerialMode()) = CosDensityMethod(N, M, mode)
export CosDensityMethod

"""
    CosDensity

Density of the log-return of [`CosDensityMethod`](@ref), returned by [`density`](@ref). The range `[a, b]` is the one
of `CosMethod`, from a Chernoff bound on the tails with `ε = 1e-14`. The expansion converges exponentially for smooth
densities: `N = 64` already reaches machine precision in Black Scholes. The error is absolute: far in the tails, where
the density is below about `1e-14`, it can be slightly negative, and its relative error, which is the one of a score,
grows.
"""
struct CosDensity{num_1, num_2, num_3} <: AbstractDensity
    coefficients::num_1
    u::num_2
    a::num_3
    b::num_3
    function CosDensity(coefficients::num_1, u::num_2, a::num_3, b::num_3) where {num_1, num_2, num_3}
        return new{num_1, num_2, num_3}(coefficients, u, a, b)
    end
end

# The range of the density, its frequencies and the weights of its series (the k = 0 term halved): constants for
# differentiation, in functions marked @non_differentiable (#98). The frequencies are those of cos_frequencies, in a
# function of their own: the density stores them next to its active coefficients, so the Enzyme extension cannot mark
# them inactive (a constant array stored with active data needs runtime activity). Unlike those of the COS pricer, which
# follow its range (#64), they are constants.
# The range through ignore_derivatives_mod, not v_value_mod: Mooncake ignores the mark, and only the hook is a
# zero-derivative primitive for it (with v_value_mod its gradients moved the range, 1e-8 off on the GPU, #106).
cos_density_range(mcProcess, rT, dT, T) = ignore_derivatives_mod.(compute_chernorff_limits(mcProcess, rT, dT, T))
cos_density_frequencies(du, N, mode) = FinancialFFT.adapt_array([k * du for k = 0:N], mode)
cos_series_weights(N) = PatternVector(N + 1, InitialValuePattern(Int8(1), Int8(2)))
ChainRulesCore.@non_differentiable cos_density_range(::Any, ::Any, ::Any, ::Any)
ChainRulesCore.@non_differentiable cos_density_frequencies(::Any, ::Any, ::Any)
ChainRulesCore.@non_differentiable cos_series_weights(::Any)

function density(mcProcess::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve, method::CosDensityMethod, T)
    mode = FinancialMonteCarlo.execution_mode(method)
    N = method.N
    rT = FinancialMonteCarlo.integral(zero_rate.r, T)
    dT = FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T)
    # constants for differentiation, from functions marked @non_differentiable (no closure for Zygote to trace, #98)
    a, b = cos_density_range(mcProcess, rT, dT, T)
    bma = b - a
    du = pi / bma
    u = cos_density_frequencies(du, N, mode)
    weight = cos_series_weights(N)
    drift_minus_a = rT - dT - FinancialFFT.characteristic_exponent_i(1, mcProcess, T) - a
    # Re[φ(u) exp(-i u a)] for the characteristic function φ of log(S_T / S_0)
    # The exponent first, by its vectorized form, then the coefficients: one broadcast of the whole expression was not
    # inferred on Julia 1.10 (the closure that flattens it), and Enzyme failed on the dynamic call there. A named
    # scalar kernel fixed that but made Zygote 1.2x slower (a pullback per element instead of the rules of +, *, exp).
    char_exp = FinancialFFT.characteristic_exponent_vi(u .* im, mcProcess, T)
    coefficients = @. weight * exp_mod(char_exp + u * drift_minus_a * im) / bma
    return CosDensity(coefficients, u, a, b)
end

# Clenshaw recurrence of Σ c_k cos(k θ), in Reinsch's form (the ends of the range are θ = 0 and π): one sincos per
# point instead of one cos per term. Beyond the range the series is periodic: the interface masks it.
density_value(f::CosDensity, y) = clenshaw_cos_sum(f.coefficients, (y - f.a) * (pi / (f.b - f.a)))

# At an array of points, with broadcasts and a reduction only: the coefficients are arguments of the broadcast, not
# captured, for ReverseDiff, and the kernels run on the GPU. y of any shape: the pricers pass a matrix (nodes × strikes).
function density_array(f::CosDensity, y::AbstractArray)
    y_vec = vec(y)
    values = sum(@. f.coefficients' * cos(f.u' * (y_vec - f.a)); dims = 2)
    return reshape(values, size(y))
end
# On the CPU, the Clenshaw recurrence at each point (map, for ReverseDiff: the coefficients may be tracked).
# Both without the tail of coefficients below floatmin / eps, once per call (clenshaw_trim, #96): density_value is the
# recurrence, and u is not read there.
clenshaw_trim(f::CosDensity) = CosDensity(clenshaw_trim(f.coefficients), f.u, f.a, f.b)
function density_array(f::CosDensity, y::AbstractArray, ::FinancialMonteCarlo.SerialMode)
    f_sum = clenshaw_trim(f)
    return map(y_j -> density_value(f_sum, y_j), y)
end
density_array(f::CosDensity, y::Array, ::FinancialMonteCarlo.SerialMode) = density_array_points(f, y)
# The angles of density_value at every point, then the series at all of them, the points eight at a time (#123).
function density_array_points(f, y)
    f_sum = clenshaw_trim(f)
    θ = @. (y - f_sum.a) * (pi / (f_sum.b - f_sum.a))
    return reshape(clenshaw_cos_sums(f_sum.coefficients, vec(θ)), size(y))
end
# The price of CosDensityMethod (#106): the Simpson sums of the density times the put payoff, in closed form.
# The grid of a strike is uniform, y_ij - a = z_diff_j i / M + δ_j, where δ_j = log(K_j / S0) - value(log(K_j / S0)) is
# zero in value and carries the derivatives in S0 and K. The put of strike j is then
#   Σ_k c_k Re[exp(i u_k δ_j) S_kj],   S_kj = Σ_i p_ij exp(i u_k z_diff_j i / M),
# with p_ij the Simpson weights times the payoff: S is a sum of geometric series (two for the vanilla payoff 1 - e^z),
# a constant for differentiation, and only the (N + 1) × K broadcast with the coefficients is differentiated. The same
# quadrature as density_integral_price, regrouped: on the GPU it replaces the (M + 1) × K × (N + 1) broadcast (0.4-0.8 GB
# per gradient of a smile of 101 strikes), on the CPU the Clenshaw recurrence at each node.

# exp(s) - 1 for a complex s, without cancellation near 0.
complex_expm1(s) = complex(@muladd(expm1(real(s)) * cos(imag(s)) - 2 * sin(imag(s) / 2)^2), exp(real(s)) * sin(imag(s)))
# Σ_{i=0}^{n-1} exp(i s), as expm1(n s) / expm1(s) (n at s = 0).
function geometric_sum(s, n)
    d = complex_expm1(s)
    return ifelse(iszero(s), complex(convert(typeof(real(s)), n)), complex_expm1(n * s) / ifelse(iszero(d), one(d), d))
end
# Σ_{i=0}^{M} w_i exp(i s) with the Simpson weights w = 1, 4, 2, 4, …, 2, 4, 1 (M even):
# 2 Σ_{i=0}^{M} exp(i s) + 2 Σ_{i odd} exp(i s) - 1 - exp(M s).
simpson_geometric_sum(s, M) = 2 * geometric_sum(s, M + 1) + 2 * exp(s) * geometric_sum(2 * s, M ÷ 2) - 1 - exp(M * s)
# Σ_i w_i payoff(z_i) exp(i θ i) on z_i = z_min + z_diff i / M, with step = z_diff / M: payoff 1 (Val(false), binary)
# or 1 - exp(z_i) (Val(true), vanilla).
simpson_payoff_sum(::Val{false}, θ, step, z_min, M) = simpson_geometric_sum(complex(zero(θ), θ), M)
simpson_payoff_sum(::Val{true}, θ, step, z_min, M) = simpson_geometric_sum(complex(zero(θ), θ), M) - exp_or_zero(z_min) * simpson_geometric_sum(complex(step, θ), M)
# Real and imaginary parts of S (frequencies × strikes, or a vector for one strike) at the values of log(K / S0): a
# constant for differentiation (@non_differentiable; inactive for Enzyme, a zero-derivative primitive for Mooncake).
function cos_density_strike_sums(u, a, b, log_K_S0_val, M, opt)
    z_min = @. a - log_K_S0_val
    z_diff = @. max(0, min(log_K_S0_val - a, b - a))
    M_FT = convert(typeof(a), M)
    step = z_diff ./ M_FT
    # the payoff as a Val: the option, with its device arrays, cannot enter the kernel
    is_vanilla = Val(opt isa VanillaPayoff)
    S = @. ifelse(iszero(z_diff), zero(z_diff), z_diff / (3 * M_FT)) * simpson_payoff_sum(is_vanilla, u * step, step, z_min, M)
    return real.(S), imag.(S)
end
ChainRulesCore.@non_differentiable cos_density_strike_sums(::Any, ::Any, ::Any, ::Any, ::Any, ::Any)
# The value of log(K / S0), computed again here (one strike per column, as log_K_S0), in a function marked
# @non_differentiable and inactive for Enzyme: Zygote differentiates ignore_derivatives_mod of a scalar as the identity
# (a single option lost the put in the derivative in S0, #106), and a function returning its argument let Enzyme on
# Julia 1.11 take log_K_S0 for its value, so that log_K_S0 - log_K_S0_val had no derivative (a single option again).
@noinline log_moneyness_value(K, S0) = ignore_derivatives_mod(transpose(@. log(K / S0)))
ChainRulesCore.@non_differentiable log_moneyness_value(::Any, ::Any)

function density_integral_price(mcProcess, und, r, f::CosDensity, M, opt, mode)
    T = opt.T
    S0 = und.S0
    rT = FinancialMonteCarlo.integral(r.r, T)
    dT = FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T)
    # one strike per column
    log_K_S0 = transpose(@. log(opt.K / S0))
    log_K_S0_val = log_moneyness_value(opt.K, S0)
    re_S, im_S = cos_density_strike_sums(v_value_mod.(f.u), f.a, f.b, log_K_S0_val, M, opt)
    uδ = @. f.u * (log_K_S0 - log_K_S0_val)
    put_sum = column_sums(@. f.coefficients * @muladd(cos(uδ) * re_S - sin(uδ) * im_S))
    df = exp(-rT)
    put_price = adjust_price_adimensional(put_sum, opt) .* df
    return put_to_option(put_price, S0 * exp(-dT), df, opt)
end

# density_values of a density and points on the CPU: the recurrence too, without the N × K array of the broadcast
# (7-10 times faster at 1000 points with N = 64-512, and no allocation but the result).
# A broadcast with the density as an argument (a Ref, by Base.broadcastable of AbstractDensity), not map: map allocates
# with similar(y), and Enzyme cannot tell that the values stored there, active when the density is, are allowed in an
# array derived from constant points.
density_array(f::CosDensity{<:Array}, y::Array) = density_array_points(f, y)
