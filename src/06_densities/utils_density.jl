# Shared by the densities and by the methods that price with them.

# The given size of a density method: N, its cosine terms or the power of two of its grid points, and the M Simpson intervals of a price.
struct DensityGrid{num_1 <: Integer, num_2 <: Integer} <: FixedSize
    N::num_1
    M::num_2
    function DensityGrid(N::num_1, M::num_2) where {num_1 <: Integer, num_2 <: Integer}
        check_density_method(N, M)
        return new{num_1, num_2}(N, M)
    end
end

# The range [a, b] of a density, a constant for differentiation: a grid moving with the parameters would add the derivative
# of the interpolation error to the scores of the FFT density. Through ignore_derivatives_mod, not v_value_mod: Mooncake
# ignores the mark, and only the hook is a zero-derivative primitive for it (with v_value_mod its gradients moved the
# range, 1e-8 off on the GPU, #106).
density_range(mcProcess, rT, dT, T) = ignore_derivatives_mod.(compute_chernorff_limits(mcProcess, rT, dT, T))
ChainRulesCore.@non_differentiable density_range(::Any, ::Any, ::Any, ::Any)

# Zero outside the range [f.a, f.b] of the density, where its expansion or its grid says nothing (the cosine series is
# periodic there). The test is on the values: the range is a constant for differentiation.
mask_outside_range(f, y::Number, value) = ifelse(f.a <= v_value_mod(y) <= f.b, value, zero(value))
# The test at an array of points, a constant for differentiation, in a function of its own that the Enzyme extension marks
# inactive (it cannot tell the ends of the range, fields of a density with active values, from active memory).
inside_range(a, b, y) = @. a <= v_value_mod(y) <= b
ChainRulesCore.@non_differentiable inside_range(::Any, ::Any, ::Any)
function mask_outside_range(f, y::AbstractArray, value)
    is_inside = inside_range(f.a, f.b, y)
    return @. ifelse(is_inside, value, zero(value))
end

# Put payoff at a log-moneyness z <= 0, per unit of strike for vanilla options.
density_put_payoff(::VanillaPayoff) = z -> 1 - exp(z)
density_put_payoff(::BinaryPayoff) = z -> one(z)

function pricer(mcProcess::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, r::FinancialMonteCarlo.AbstractZeroRateCurve, method::AbstractDensityMethod{<:FixedSize}, opt_::FourierPayoff)
    mode = FinancialMonteCarlo.execution_mode(method)
    opt = FinancialMonteCarlo.to_mode(opt_, mode)
    f = density(mcProcess, und, r, method, opt.T)
    return density_integral_price(mcProcess, und, r, f, method.grid.M, opt, mode)
end

# Log-moneyness z = log(S_T / K) from the left end a of the range of a density to the strike, M Simpson intervals for each
# strike (one per column), and the weights of Simpson's rule times the put payoff: a constant for differentiation, in a
# function of its own so that the Enzyme extension can mark it inactive (Enzyme ignores the marks of ChainRules, and cannot
# tell that the ends of the range, fields of a density with active values, are constants). The density is ~ε at a.
function density_integration_grid(a, b, log_K_S0_val, M, opt, mode)
    z_min = @. a - log_K_S0_val
    z_diff = @. max(0, min(log_K_S0_val - a, b - a))
    # a vector, not a float range (see the nodes of carrmadan.jl): k / M is rounded once, as the range is
    M_FT = convert(typeof(a), M)
    t = adapt_array([k / M_FT for k = 0:M], mode)
    z_grid = @muladd @. z_min + z_diff * t
    simpson = PatternVector(M + 1, PaddedEvenOddPattern(Int8(1), Int8(4), Int8(2), Int8(1)))
    put_payoff = density_put_payoff(opt)
    return z_grid, @. simpson * put_payoff(z_grid) * z_diff / (3 * M)
end
# The grid at the values of log(K / S0), which Mooncake differentiates through the hook (it ignores the mark).
constant_integration_grid(a, b, log_K_S0, M, opt, mode) = density_integration_grid(a, b, ignore_derivatives_mod(log_K_S0), M, opt, mode)
ChainRulesCore.@non_differentiable constant_integration_grid(::Any, ::Any, ::Any, ::Any, ::Any, ::Any)

# Price of opt from a density f of the log-return: Simpson's rule on M intervals of log-moneyness for the put, whose
# integration domain ends at the strike, so that the kink of the payoff is an endpoint; the call by parity. Quadrature:
# Simpson's rule, weights (1, 4, 2, 4, …, 2, 4, 1) h / 3, error O(M⁻⁴): it sets the accuracy of the density pricers,
# about 5e-10 at the default M = 2^10 on a Black Scholes call, whatever the accuracy of the density (#88).
function density_integral_price(mcProcess, und, r, f, M, opt, mode)
    T = opt.T
    S0 = und.S0
    rT = FinancialMonteCarlo.integral(r.r, T)
    dT = FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T)
    K = opt.K
    # one strike per column
    log_K_S0 = transpose(@. log(K / S0))
    # the grid is a constant for differentiation (#98: marked @non_differentiable, with the hook inside for Mooncake)
    z, payoff = constant_integration_grid(f.a, f.b, log_K_S0, M, opt, mode)
    # the nodes are inside the range: no mask
    f_z = density_array(f, z .+ log_K_S0, mode)
    df = exp(-rT)
    return option_from_put(column_sums(payoff .* f_z), S0 * exp(-dT), df, opt)
end
