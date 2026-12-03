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
# them inactive (a constant array stored with active data needs runtime activity), as it does for the COS pricer.
cos_density_range(mcProcess, rT, dT, T) = v_value_mod.(compute_chernorff_limits(mcProcess, rT, dT, T))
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
    coefficients = @. weight * exp_mod(FinancialFFT.characteristic_exponent_i(u * im, mcProcess, T) + u * drift_minus_a * im) / bma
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
# density_values of a density and points on the CPU: the recurrence too, without the N × K array of the broadcast
# (7-10 times faster at 1000 points with N = 64-512, and no allocation but the result).
# A broadcast with the density as an argument (a Ref, by Base.broadcastable of AbstractDensity), not map: map allocates
# with similar(y), and Enzyme cannot tell that the values stored there, active when the density is, are allowed in an
# array derived from constant points.
density_array(f::CosDensity{<:Array}, y::Array) = density_value.(clenshaw_trim(f), y)
