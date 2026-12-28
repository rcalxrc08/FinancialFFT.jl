# A control variate on top of a method (#99): the method prices the model and a reference with a closed form on the same
# nodes, and their difference is added to the closed form. Every method is linear in the characteristic function, so this is
# the method applied to the difference of the two, and nothing here depends on the method. What a method may add is the size it
# needs for a difference (difference_size, at the end of this file), smaller than for a price:
# the function of the log-strike k that LewisMethod rebuilds decays like exp(-|k| / 2) whatever the model, and the step of the
# quadrature follows from that length, while the difference of two prices is one of two time values, which decays like the tails of the laws.
# COS has no such term (its range is that of the law): there the subtraction gains nothing (D-029).

"""
    ControlVariate(method; reference = nothing)

Prices with `method` and a control variate: `method` prices the model and a reference model on the same nodes, and the difference is
added to the closed form of the reference. The errors of the two prices cancel in part, so the method needs fewer nodes for the same
error: `ControlVariate(LewisMethod(ε))` about a third of the terms of [`CosMethod`](@ref)`(ε)`. A one-off price is usually slower than with
`CosMethod(ε)`, because choosing the nodes costs more than it saves: use it with a pricing plan, which chooses them once.

# Arguments
- `method`: any pricing method of the package, in its execution mode. The nodes are chosen for the difference with [`LewisMethod`](@ref)`(ε)` and
  [`CarrMadanMethod`](@ref)`(ε)`; the other methods keep their own sizes. `CosMethod` gains nothing from a control variate.
- `reference` (keyword): the model whose prices are subtracted and added back. `nothing` (default) is Black–Scholes with
  the volatility that gives the `E[sqrt(S_T)]` of the model, at each maturity. A given one needs a characteristic exponent here and a
  closed form in FinancialClosedForms.jl (`AnalyticMethod`): today `BlackScholesProcess`.

The nodes of a tolerance come from bounds on the prices of the two models, which hold up to the largest finite moment of the model,
`FinancialFFT.exponential_moment_bound`. `LewisMethod(ε)` does not trust its default, `Inf`: a model that declares no
bound gets a step that is safe for every model, with more nodes.

```julia
model = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04)
pricer(model, Underlying(100.0), ZeroRate(0.02), ControlVariate(LewisMethod(1e-6)), EuropeanOption(1.0, 110.0))
```
"""
struct ControlVariate{M <: AbstractIntegrationMethod, R <: Union{Nothing, FinancialMonteCarlo.BaseProcess}} <: AbstractIntegralMethod{Sizing}
    # its size is that of this method. The supertype says Sizing and no more: the declaration of a struct cannot take the sizing out of M, where a plan reads it (plans.jl)
    method::M
    reference::R
end
ControlVariate(method; reference = nothing) = ControlVariate(method, reference)
export ControlVariate;
FinancialMonteCarlo.execution_mode(method::ControlVariate) = FinancialMonteCarlo.execution_mode(method.method)
FinancialMonteCarlo.with_mode(method::ControlVariate, mode) = ControlVariate(FinancialMonteCarlo.with_mode(method.method, mode), method.reference)

# The reference at the maturity T: the given one, or Black–Scholes with the same E[(S_T / F)^(1/2)] = exp(-σ² T / 8), the
# characteristic function at the centre of the line of LewisMethod. It needs no moment beyond the first, so it exists for
# every model. Its volatility keeps its derivatives, so those of the difference are small where the difference is (both
# vanish for Black–Scholes itself).
control_reference(reference, _, _) = reference
control_reference(::Nothing, model, T) = BlackScholesProcess(sqrt(-8 * (characteristic_exponent_i(1 // 2, model, T) - characteristic_exponent_i(1, model, T) / 2) / T))

# The closed form of a reference: FinancialClosedForms' AnalyticMethod, for each model it has and in the mode of the method. It has no binary
# options: FinancialToolbox's formula, for Black–Scholes.
# AnalyticMethod (0.1.7, FinancialClosedForms.jl#15) converts the rates to the type of the spot, which fails for a rate that alone carries derivatives: the spot
# takes their number type, in its own precision.
function reference_price(reference, und, zero_rate, opt::VanillaPayoff, mode)
    dividend = FinancialMonteCarlo.dividend(und)
    S0 = und.S0 + spot_zero(und.S0, FinancialMonteCarlo.integral(zero_rate.r, opt.T)) + spot_zero(und.S0, FinancialMonteCarlo.integral(dividend, opt.T))
    return pricer(reference, Underlying(S0, dividend), zero_rate, AnalyticMethod(; mode), opt)
end
spot_zero(S0, ::AbstractFloat) = zero(S0)
spot_zero(_, rate) = zero(rate)
function reference_price(reference::BlackScholesProcess, und, zero_rate, opt::BinaryPayoff, _)
    T = opt.T
    r, d = FinancialMonteCarlo.integral(zero_rate.r, T) / T, FinancialMonteCarlo.integral(FinancialMonteCarlo.dividend(und), T) / T
    return blsbin.(und.S0, opt.K, r, T, reference.σ, d, opt.isCall)
end

# The model minus the reference, for one payoff: what a method chooses its size for.
struct ModelDifference{M <: FinancialMonteCarlo.BaseProcess, R <: FinancialMonteCarlo.BaseProcess}
    model::M
    reference::R
end

function pricer(mcProcess::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve, method_::ControlVariate, abstractPayoff_::FourierPayoff)
    mode = FinancialMonteCarlo.execution_mode(method_)
    abstractPayoff = FinancialMonteCarlo.to_mode(abstractPayoff_, mode)
    reference = control_reference(method_.reference, mcProcess, abstractPayoff.T)
    method = difference_method(method_.method, ModelDifference(mcProcess, reference), und, zero_rate, abstractPayoff)
    return pricer(mcProcess, und, zero_rate, method, abstractPayoff) .- pricer(reference, und, zero_rate, method, abstractPayoff) .+ reference_price(reference, und, zero_rate, abstractPayoff, mode)
end

# --- the size of a method for a difference ---

# The method with the size for a difference: as given by default, a tolerance included, which then sizes each price. A method adds its own to choose
# the size from its tolerance for the difference.
difference_size(method, difference, und, zero_rate, opt) = method
fixed_size(method::ControlVariate, model, und, zero_rate, opt) = @set method.method = difference_size(method.method, ModelDifference(model, control_reference(method.reference, model, opt.T)), und, zero_rate, opt)
# The method that prices both models: with that size, and what would otherwise follow each model shared. A constant for differentiation.
difference_method(method, difference, und, zero_rate, opt) = shared_method(difference_size(method, difference, und, zero_rate, opt), difference, und, zero_rate, opt)
shared_method(method, difference, und, zero_rate, opt) = method
# one damping for the two models, whose copies would not cancel otherwise
shared_method(method::CarrMadanMethod, difference, und, zero_rate, opt) = @set method.α = carr_madan_damping(difference, opt.T, to_float_type(fft_float_type(und, zero_rate, opt.T), method.α))
ChainRulesCore.@non_differentiable difference_method(::Any, ::Any, ::Any, ::Any, ::Any)

carr_madan_damping(difference::ModelDifference, T, α) = min(carr_madan_damping(difference.model, T, α), carr_madan_damping(difference.reference, T, α))

# Whether exponential_moment_bound was declared: its default is Inf, so an infinite bound counts only for the models known to have
# every moment. A new model with every moment finite joins the list.
const EveryMomentFinite = Union{BlackScholesProcess, MertonProcess, FinancialMonteCarlo.LogNormalMixture, FinancialMonteCarlo.HestonProcess}
moment_bound_declared(model, T) = model isa EveryMomentFinite || isfinite(exponential_moment_bound(model, 1, T)) || isfinite(exponential_moment_bound(model, -1, T))
# The largest p and q with E[S_T^p] and E[S_T^-q] finite: 1 and 0 for every model.
moment_strip(model, T) = moment_bound_declared(model, T) ? (exponential_moment_bound(model, 1, T), exponential_moment_bound(model, -1, T)) : (true, false)

# The distance L at which the copies of the difference of the prices, at the multiples of L, are below ε / 4 on each side, for a method on
# the line Re z = σ (1/2 for Lewis, 1 + α for Carr-Madan). In units of F exp(-rT) (vanilla) or exp(-rT) (binary), with
# k = log(K / F) and Ψ(z) = ψ(z) - z ψ(1), the copy of a time value (vanilla) or of a tail probability (binary) at k ± L is at most
#   exp(Ψ(σ ± s) + e - s (L ± k) - (σ - δ) k),   δ = 1 for a vanilla, 0 for a binary,
# for every s > 0 whose moment σ ± s is finite, p = σ + s >= δ on the right and q = s - σ >= 0 on the left: Chernoff bounds, with
#   e = (p - 1) log(p - 1) - p log p or q log q - (q + 1) log(q + 1) for a vanilla, from (y - 1)₊ <= exp(e) y^p; 0 for a binary.
# Every admissible s gives a valid L: the best one of a grid will do (four points per octave, 1% above the minimum), without a root search. The moments 1 and 0, known
# for every model, give the L of LewisMethod(ε) for a vanilla.
function difference_aliasing_distance(model, T, moments, σ::FT, corr::FT, ks, log_ratio::FT, opt) where {FT}
    δ = opt isa VanillaPayoff
    function distance(z, s, e)
        Λ = v_value_mod(characteristic_exponent_i(z, model, T)) - z * corr + e + log_ratio
        return maximum(k -> (Λ - (σ - δ) * k) / s - sign(z - σ) * k, ks)
    end
    xlogx(x) = x > 0 ? x * log(x) : zero(x)
    right(p) = distance(p, p - σ, δ * (xlogx(p - 1) - xlogx(p)))
    left(q) = distance(-q, q + σ, δ * (xlogx(q) - xlogx(q + 1)))
    # the smallest value of bound on [low, high): at low (if admissible), then towards high, or without end for an infinite one
    function smallest(bound, low, high, start)
        L = start ? bound(low) : FT(Inf)
        for j = -12:48
            τ = exp2(FT(j) / 4)
            # below high by a margin: there the exponent is infinite or meaningless
            t = min(τ / (1 + τ / (high - low)), (high - low) * (1 - sqrt(eps(FT))))
            t > 0 || continue
            L_t = bound(low + t)
            # false for NaN
            L_t < L && (L = L_t)
        end
        return L
    end
    low = max(σ, FT(δ))
    L_right = smallest(right, low, FT(moments[1]), low > σ)
    # the first moment, for a binary: E[S_T] is finite whatever the model
    low < 1 && (L_right = min(L_right, right(one(FT))))
    return max(L_right, smallest(left, zero(FT), FT(moments[2]), true))
end
# For the model and the reference of a difference: the larger of the two.
function difference_aliasing_distance(difference::ModelDifference, setup, σ, opt)
    (; T, rT, F0, K_min, K_max, ε) = setup
    ks = (log(K_min / F0) - rT, log(K_max / F0) - rT)
    # weight 2 on the first copy covers the further ones, which decrease geometrically
    log_ratio = log(8 * (opt isa VanillaPayoff ? F0 : exp(-rT)) / ε)
    bound(model, moments) = difference_aliasing_distance(model, T, moments, σ, to_float_type(typeof(σ), characteristic_exponent_i(1, model, T)), ks, log_ratio, opt)
    (; model, reference) = difference
    # beyond the first moment Carr-Madan needs those of the model: it trusts exponential_moment_bound for its damping
    moments = σ < 1 ? moment_strip(model, T) : (exponential_moment_bound(model, 1, T), exponential_moment_bound(model, -1, T))
    return max(bound(model, moments), bound(reference, moment_strip(reference, T)))
end

# LewisMethod(ε): half of ε for the truncation, a quarter for each side of the aliasing.
function difference_size(method::LewisMethod{<:Tolerance}, difference, und, zero_rate, opt)
    setup = lewis_error_setup(difference.model, und, zero_rate, opt, method.grid.ε)
    reference_modulus = lewis_error_setup(difference.reference, und, zero_rate, opt, method.grid.ε).modulus
    # the sum of the two moduli, not the modulus of the difference: as many nodes on every model but Black–Scholes itself,
    # and it covers the derivatives too where the two models are close
    modulus(v) = setup.modulus(v) + reference_modulus(v)
    A_min = truncation_frequency_bound(modulus, setup.scale, setup.ε / 2, setup.ε)
    return @set method.grid = lewis_grid(A_min, difference_aliasing_distance(difference, setup, one(setup.ε) / 2, opt), method.grid)
end

# CarrMadanMethod(ε): half of ε for the interpolation and the truncation, a quarter for each side of the aliasing.
function difference_size(method::CarrMadanMethod{<:Tolerance}, difference, und, zero_rate, opt)
    FT, T, S0, rT, dT, K_min, K_max, corr, ε = fft_error_setup(difference.model, und, zero_rate, opt, method.grid.ε)
    F0 = S0 * exp(-dT)
    α_d = to_float_type(FT, carr_madan_damping(difference, T, to_float_type(FT, method.α)))
    den = carr_madan_factor(opt)
    # the characteristic function of log(S_T / F) at z
    φ(z, model, corr) = exp_or_zero(characteristic_exponent_i(z, model, T) - z * corr)
    corr_reference = to_float_type(FT, characteristic_exponent_i(1, difference.reference, T))
    modulus(v) = (z = complex(1 + α_d, v); v_value_mod(abs(φ(z, difference.model, corr) - φ(z, difference.reference, corr_reference))) / sqrt(den(α_d^2 + v^2) * abs2(z)))
    # the price is F0 exp(-α k) times the damped call, k = log(K / F), divided by K for a binary
    scale = F0 * exp(-α_d * (log(K_min / S0) - rT + dT)) / (opt isa BinaryPayoff ? K_min : one(FT))
    setup = (; T, rT, F0, K_min, K_max, ε)
    A_min = interpolation_frequency_bound(modulus, scale, ε / 2, ε)
    # the strike grid [-b, b) has to hold the strikes and the six nodes around them: the copies of a difference can be closer than a far strike
    b_strikes = max(abs(log(K_min / S0)), abs(log(K_max / S0))) + 4 * (pi / A_min)
    return @set method.grid = fft_grid_parameters(A_min, max(difference_aliasing_distance(difference, setup, 1 + α_d, opt) / 2, b_strikes), method.grid.size_max, ε)
end
