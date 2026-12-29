# All of the current implemented characteristic exponents are implemented as a real function with a complex input.
# In the scalar exponents the squares of the complex argument are products, imv * imv: what literal_pow computes for
# Complex{Float64}, while for a complex of ReverseDiff's tracked reals Base's ^ promotes the exponent and fails converting
# it to an integer (the COS frequencies carry derivatives since #64). The vectorised ones keep imv^2, a broadcast Zygote
# differentiates with its own rule (as a product its gradient of a Black-Scholes Lewis option was 1.6 times slower); the
# ReverseDiff extension evaluates them with the scalar ones.
#This allows us to compute directly the drift without the use of complex numbers.
# Namely characteristic_exponent(v)=characteristic_exponent_i(v*im)
function characteristic_exponent_i(imv, mcProcess::FinancialMonteCarlo.BlackScholesProcess)
    σ = mcProcess.σ
    adj_σ = σ^2 / 2
    val_ = imv * imv * adj_σ
    return val_
end
function characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.BlackScholesProcess, T = true)
    σ = mcProcess.σ
    adj_σ = σ^2 / 2
    val_ = @. (imv^2 * adj_σ) * T
    return val_
end

function characteristic_exponent_i(imv, mcProcess::FinancialMonteCarlo.MertonProcess)
    σ = mcProcess.σ
    sigma1 = mcProcess.σ_jump
    mu1 = mcProcess.μ_jump
    lam = mcProcess.λ
    adj_σ = σ^2 / 2
    adj_σ₀ = sigma1^2 / 2
    val = adj_σ * (imv * imv) + lam * (exp_or_zero(imv * (adj_σ₀ * imv + mu1)) - 1)
    return val
end

function characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.MertonProcess, T = true)
    σ = mcProcess.σ
    sigma1 = mcProcess.σ_jump
    mu1 = mcProcess.μ_jump
    lam = mcProcess.λ
    adj_σ = σ^2 / 2
    adj_σ₀ = sigma1^2 / 2
    val = @. (adj_σ * imv^2 + lam * (exp_or_zero(imv * (adj_σ₀ * imv + mu1)) - 1)) * T
    return val
end

function characteristic_exponent_i(imv, mcProcess::FinancialMonteCarlo.KouProcess)
    σ = mcProcess.σ
    lamp = mcProcess.λ₊
    lamm = mcProcess.λ₋
    p = mcProcess.p
    λ = mcProcess.λ

    adj_σ = σ^2 / 2
    one_minus_p = 1 - p
    val_ = imv * (adj_σ * imv + λ * (p / (lamp - imv) - one_minus_p / (lamm + imv)))
    return val_
end

function characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.KouProcess, T = true)
    σ = mcProcess.σ
    lamp = mcProcess.λ₊
    lamm = mcProcess.λ₋
    p = mcProcess.p
    λ = mcProcess.λ

    adj_σ = σ^2 / 2
    one_minus_p = 1 - p
    val_ = @. (imv * (adj_σ * imv + λ * (p / (lamp - imv) - one_minus_p / (lamm + imv)))) * T
    return val_
end

# log(1 - x) and 1 - sqrt(1 - x) of the exponents of Variance Gamma and NIG. At a real argument (the drift, the exponents of the
# range) x is small, κ times a number of order σ², and the difference from 1 loses its digits: in Float32 the drift had errors up to 23 and
# 27 eps, half an eps with these forms (D-033). A complex argument keeps the plain formulas: there the error is in the terms of a
# series, and the noise of the loss of a calibration did not get smaller with the other forms.
log_one_minus(x) = log(1 - x)
log_one_minus(x::Real) = log1p(-x)
one_minus_sqrt(x) = 1 - sqrt_mod(1 - x)
one_minus_sqrt(x::Real) = x / (1 + sqrt_mod(1 - x))
function characteristic_exponent_i(imv, mcProcess::FinancialMonteCarlo.VarianceGammaProcess)
    σ = mcProcess.σ
    θ = mcProcess.θ
    κ = mcProcess.κ
    adj_σ = σ^2 * κ / 2
    adj_θ = θ * κ
    val_ = -inv(κ) * log_one_minus(imv * (imv * adj_σ + adj_θ))

    return val_
end
function characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.VarianceGammaProcess, T = true)
    σ = mcProcess.σ
    θ = mcProcess.θ
    κ = mcProcess.κ
    adj_σ = σ^2 * κ / 2
    adj_θ = θ * κ
    val_ = @. (-inv(κ) * log(1 - imv * (imv * adj_σ + adj_θ))) * T

    return val_
end

function characteristic_exponent_i(imv, mcProcess::FinancialMonteCarlo.NormalInverseGaussianProcess)
    σ = mcProcess.σ
    θ = mcProcess.θ
    κ = mcProcess.κ
    adj_σ = σ^2 * κ
    adj_θ = 2 * θ * κ
    val_ = one_minus_sqrt(imv * (imv * adj_σ + adj_θ)) / κ

    return val_
end
function characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.NormalInverseGaussianProcess, T = true)
    σ = mcProcess.σ
    θ = mcProcess.θ
    κ = mcProcess.κ
    adj_σ = σ^2 * κ
    adj_θ = 2 * θ * κ
    val_ = @. ((1 - sqrt_mod(1 - imv * (imv * adj_σ + adj_θ))) / κ) * T

    return val_
end

# Log of E[exp(imv * X_T)], where X_T is the driftless log price. It is linear in T for a Lévy process, which only needs the
# methods above; a process that is not Lévy defines these ones instead. The vectorised exponents above multiply by T
# inside their broadcast (the default `true` is exact): `.* T` after it made a second complex array per call (#111); the
# fallback below serves a Lévy process without that argument.
characteristic_exponent_i(imv, mcProcess::FinancialMonteCarlo.LevyProcess, T) = characteristic_exponent_i(imv, mcProcess) * T
characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.LevyProcess, T) = characteristic_exponent_vi(imv, mcProcess) .* T

# LogNormalMixture, which is not a Lévy process: the log price at T has a mixture of normal laws, so the exponent is
# log(Σⱼ wⱼ exp(ηⱼ² c)), c = z (z - 1) T / 2. The drift of each law is in it, as in Heston's: it is 0 at z = 1. The term with the largest
# modulus is taken out of the sum, so that no exponential overflows; it cancels in the derivatives, so its choice is a constant.
@muladd function characteristic_exponent_i(imv, mcProcess::FinancialMonteCarlo.LogNormalMixture, T)
    weights, variances = FinancialMonteCarlo.mixture_weights(mcProcess), map(η -> η^2, mcProcess.η)
    c = imv * (imv - 1) * (T / 2)
    volatilities = map(v_value_mod, mcProcess.η)
    largest = variances[v_value_mod(real(c)) < 0 ? argmin(volatilities) : argmax(volatilities)]
    return largest * c + log(sum(map((w, v) -> w * exp_or_zero((v - largest) * c), weights, variances)))
end
# In broadcasts of its steps, 30% faster than one of the kernel above, and which Zygote differentiates with its rules. The smallest variance has the
# largest term where Re c < 0; elsewhere, near the real axis with the damping of Carr-Madan, Re c is of the order of T.
@muladd function characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.LogNormalMixture, T)
    weights, variances = FinancialMonteCarlo.mixture_weights(mcProcess), map(η -> η^2, mcProcess.η)
    c = @. imv * (imv - 1) * (T / 2)
    smallest = variances[argmin(map(v_value_mod, mcProcess.η))]
    terms = map((w, v) -> (@. w * exp_or_zero((v - smallest) * c)), weights, variances)
    total = broadcast(+, terms...)
    return @. smallest * c + log(total)
end

# Formulation of Albrecher et al. ("The little Heston trap"), where the principal branches of sqrt and log are continuous.
# It is even in γ, and exp(-γ * T) does not overflow.
# The constants of the Heston exponent: κ + λ, ρσ, σ², κθ / σ², v0.
function heston_constants(mcProcess::FinancialMonteCarlo.HestonProcess)
    σ = mcProcess.σ
    σ² = σ^2
    return mcProcess.κ + mcProcess.λ, mcProcess.ρ * σ, σ², mcProcess.κ * mcProcess.θ / σ², mcProcess.σ₀^2
end
# The exponent at one argument. @inline: broadcast as one kernel it is as fast as six broadcasts of its steps, and a
# sixth of the memory; not inlined it was 5% slower (#111).
@inline function heston_exponent(imv, κ_s, ρσ, σ², adj_κθ, v0, T)
    β = κ_s - ρσ * imv
    α = imv * (imv - 1)
    γ = sqrt_mod(β * β - σ² * α)
    v0α = v0 * α
    heston_decayed(γ, T) && return heston_limit(γ, β, heston_log_ratio(γ, β), v0α / (γ + β), adj_κθ, T)
    return heston_transient(γ, β, v0α, adj_κθ, T)
end
# exp(-γT) is all that is not linear in T. Where it is below eps, with a margin of e⁻⁴ for the derivatives, 1 ± exp(-γT) is 1 to
# rounding and the exponent is a line in T, whose log and ratio do not depend on the maturity (D-028): in the pricers most
# nodes of a given grid, since γ grows like the frequency.
@inline function heston_decayed(γ, T)
    γT = v_value_mod(real(γ)) * v_value_mod(T)
    return γT > 4 - log(eps(typeof(γT)))
end
@inline heston_log_ratio(γ, β) = log((γ + β) / (2 * γ))
@inline heston_limit(γ, β, log_ratio, v0α_ratio, adj_κθ, T) = adj_κθ * ((β - γ) * T - 2 * log_ratio) + v0α_ratio
@inline function heston_transient(γ, β, v0α, adj_κθ, T)
    exp_γT = exp_or_zero(-γ * T)
    den = γ + β + (γ - β) * exp_γT
    return adj_κθ * ((β - γ) * T - 2 * log(den / (2 * γ))) + v0α * (1 - exp_γT) / den
end
characteristic_exponent_i(imv, mcProcess::FinancialMonteCarlo.HestonProcess, T) = heston_exponent(imv, heston_constants(mcProcess)..., T)
# γ is imaginary for a large real imv, the exponent is still real as long as E[exp(imv * X_T)] is finite.
function characteristic_exponent_i(imv::Real, mcProcess::FinancialMonteCarlo.HestonProcess, T)
    val_ = real(characteristic_exponent_i(complex(imv), mcProcess, T))
    # S is a martingale: this also covers γ = 0, when κ_s = ρσ
    isone(imv) && return zero(val_)
    return val_
end
# One fused broadcast of the scalar kernel (#111): the forward modes and Mooncake 5-17% faster on Heston smiles, a sixth of the memory.
# In a function of its own, for its rule below: Zygote differentiates a broadcast of a kernel on complex numbers 10-13 times slower than its
# rules for the steps, and those launch a kernel for each step and each parameter on the device.
characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.HestonProcess, T) = heston_exponent_values(imv, heston_constants(mcProcess)..., T)
heston_exponent_values(imv, κ_s, ρσ, σ², adj_κθ, v0, T) = heston_exponent.(imv, κ_s, ρσ, σ², adj_κθ, v0, T)

# The value and the derivatives at one node, with one sqrt, one exp and one log. The exponent is holomorphic in each argument: the
# cotangent of an argument is conj(∂) times that of the result.
@inline function heston_value_and_partials(imv, κ_s, ρσ, σ², adj_κθ, v0, T)
    β = κ_s - ρσ * imv
    α = imv * (imv - 1)
    γ = sqrt_mod(β * β - σ² * α)
    exp_γT = heston_decayed(γ, T) ? zero(γ) : exp_or_zero(-γ * T)
    ψ, ∂γ, ∂β, ∂v0α, ∂adj_κθ, ∂T = heston_transient_partials(γ, β, v0 * α, exp_γT, adj_κθ, T)
    # γ² = β² - σ² α
    half_∂γ² = ∂γ / (2 * γ)
    ∂κ_s = ∂β + 2 * β * half_∂γ²
    ∂α = v0 * ∂v0α - σ² * half_∂γ²
    return ψ, (2 * imv - 1) * ∂α - ρσ * ∂κ_s, ∂κ_s, -imv * ∂κ_s, -α * half_∂γ², ∂adj_κθ, α * ∂v0α, ∂T
end
heston_argument_cotangent(partials, ψ̄) = conj(partials[2]) * ψ̄
heston_number_cotangents(partials, ψ̄) = map(∂ -> real(conj(∂) * ψ̄), Base.tail(Base.tail(partials)))
# One argument (the exponents of the truncation range), with the partials too: in Zygote.hessian the numbers are dual, and Zygote cannot
# differentiate the method of the ForwardDiff extension, which builds its result as a Dual.
function ChainRulesCore.rrule(::typeof(heston_exponent), imv::Complex, numbers::Vararg{Number, 6})
    partials = heston_value_and_partials(imv, numbers...)
    function heston_exponent_pullback(ψ̄_)
        ψ̄ = ChainRulesCore.unthunk(ψ̄_)
        return NoTangent(), heston_argument_cotangent(partials, ψ̄), heston_number_cotangents(partials, ψ̄)...
    end
    return first(partials), heston_exponent_pullback
end
function ChainRulesCore.rrule(::typeof(heston_exponent_values), imv, κ_s::Number, ρσ::Number, σ²::Number, adj_κθ::Number, v0::Number, T::Number)
    partials = heston_value_and_partials.(imv, κ_s, ρσ, σ², adj_κθ, v0, T)
    ψ = first.(partials)
    function heston_exponent_values_pullback(ψ̄_)
        ψ̄ = ChainRulesCore.unthunk(ψ̄_)
        # six sums in one pass, as a tuple
        zero_sum = real(zero(eltype(ψ)))
        numbers = mapreduce(identity, (a, b) -> map(+, a, b), Broadcast.instantiate(Broadcast.broadcasted(heston_number_cotangents, partials, ψ̄)); init = ntuple(_ -> zero_sum, Val(6)))
        return NoTangent(), heston_argument_cotangent.(partials, ψ̄), numbers...
    end
    return ψ, heston_exponent_values_pullback
end

# The part of the Heston exponent that the maturities share, at the arguments imv: what a pricing plan keeps for a grid
# (D-028). With it a maturity costs exp(-γT) and one log at the nodes where exp(-γT) has not decayed, a line in T at the others.
struct HestonGridValues{valuesType, num}
    γ::valuesType
    β::valuesType
    v0α::valuesType
    # log((γ + β) / 2γ) and v0 α / (γ + β), the limits for a long maturity
    log_ratio::valuesType
    v0α_ratio::valuesType
    adj_κθ::num
end
# In broadcasts of its steps, which Zygote differentiates with its rules.
function heston_grid_values(imv, mcProcess::FinancialMonteCarlo.HestonProcess)
    κ_s, ρσ, σ², adj_κθ, v0 = heston_constants(mcProcess)
    β = @. κ_s - ρσ * imv
    α = @. imv * (imv - 1)
    γ = @. sqrt_mod(β * β - σ² * α)
    v0α = @. v0 * α
    return HestonGridValues(γ, β, v0α, (@. log((γ + β) / (2 * γ))), (@. v0α / (γ + β)), adj_κθ)
end
# The exponent of a maturity: the operations of heston_exponent, so the same numbers, bit for bit.
@inline heston_exponent_kept(γ, β, v0α, log_ratio, v0α_ratio, adj_κθ, T) = heston_decayed(γ, T) ? heston_limit(γ, β, log_ratio, v0α_ratio, adj_κθ, T) : heston_transient(γ, β, v0α, adj_κθ, T)
heston_exponents(γ, β, v0α, log_ratio, v0α_ratio, adj_κθ, T) = heston_exponent_kept.(γ, β, v0α, log_ratio, v0α_ratio, adj_κθ, T)
maturity_exponent(values::HestonGridValues, T) = heston_exponents(values.γ, values.β, values.v0α, values.log_ratio, values.v0α_ratio, values.adj_κθ, T)
# Its derivatives in every argument, for the rule of Zygote, which is 10 times slower on a broadcast of a kernel of complex
# numbers. The exponent is holomorphic in each: the cotangent of an argument is conj(∂) times that of the result.
@inline function heston_partials(γ, β, v0α, log_ratio, v0α_ratio, adj_κθ, T)
    zero_ψ, one_ψ = zero(γ), one(γ)
    if heston_decayed(γ, T)
        line = (β - γ) * T - 2 * log_ratio
        return -adj_κθ * T * one_ψ, adj_κθ * T * one_ψ, zero_ψ, -2 * adj_κθ * one_ψ, one_ψ, line, adj_κθ * (β - γ)
    end
    _, ∂γ, ∂β, ∂v0α, ∂adj_κθ, ∂T = heston_transient_partials(γ, β, v0α, exp_or_zero(-γ * T), adj_κθ, T)
    return ∂γ, ∂β, ∂v0α, zero_ψ, zero_ψ, ∂adj_κθ, ∂T
end
# heston_transient for a given exp(-γT) (zero once it has decayed), and its derivatives in γ, β, v0 α, κθ / σ² and T.
@inline function heston_transient_partials(γ, β, v0α, exp_γT, adj_κθ, T)
    den = γ + β + (γ - β) * exp_γT
    ratio = (1 - exp_γT) / den
    line = (β - γ) * T - 2 * log(den / (2 * γ))
    ∂den = -(2 * adj_κθ + v0α * ratio) / den
    # the derivative in exp(-γT), whose own are -T exp(-γT) in γ and -γ exp(-γT) in T
    ∂exp = (∂den * (γ - β) - v0α / den) * exp_γT
    ∂γ = adj_κθ * (2 / γ - T) + ∂den * (1 + exp_γT) - ∂exp * T
    ∂β = adj_κθ * T + ∂den * (1 - exp_γT)
    return adj_κθ * line + v0α * (1 - exp_γT) / den, ∂γ, ∂β, ratio, line, adj_κθ * (β - γ) - ∂exp * γ
end
function ChainRulesCore.rrule(::typeof(heston_exponents), γ, β, v0α, log_ratio, v0α_ratio, adj_κθ::Number, T::Number)
    ψ = heston_exponents(γ, β, v0α, log_ratio, v0α_ratio, adj_κθ, T)
    function heston_exponents_pullback(ψ̄_)
        ψ̄ = ChainRulesCore.unthunk(ψ̄_)
        partials = heston_partials.(γ, β, v0α, log_ratio, v0α_ratio, adj_κθ, T)
        array_cotangent(i) = conj.(getindex.(partials, i)) .* ψ̄
        number_cotangent(i) = sum(real.(array_cotangent(i)))
        return NoTangent(), array_cotangent(1), array_cotangent(2), array_cotangent(3), array_cotangent(4), array_cotangent(5), number_cotangent(6), number_cotangent(7)
    end
    return ψ, heston_exponents_pullback
end

# A lazy argument (v * im + c) is evaluated with the vectorised exponent, in a loop of its own: faster than fusing the
# scalar exponent into the broadcast that uses it (measured on Merton without this method: LewisMethod(600, 20000) 0.95
# against 0.68 ms, FFTDensityInverter() 1.93 against 1.60 ms), at the cost of one array.
function Base.broadcasted(::S, ::typeof(characteristic_exponent_i), v::V, mcProcess, T) where {S <: Base.Broadcast.BroadcastStyle, V <: Base.Broadcast.Broadcasted}
    return characteristic_exponent_vi(v, mcProcess[], T[])
end
using ChainRulesCore: rrule_via_ad
# The pullback of the vectorised exponent is taken in the forward pass, together with its value: the exponent is
# evaluated once per gradient (issue #77), at the cost of keeping its intermediates until the backward pass.
function ChainRulesCore.rrule(config::RuleConfig{>:HasReverseMode}, ::typeof(Base.broadcasted), ::typeof(characteristic_exponent_i), v, model, T)
    res, pb_fwd = ChainRulesCore.rrule_via_ad(config, characteristic_exponent_vi, v, model, T)
    function update_pullback(slice)
        _, der_v, der_mc, der_T = pb_fwd(slice)
        return NoTangent(), NoTangent(), der_v, der_mc, der_T
    end
    return res, update_pullback
end
