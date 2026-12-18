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

# Mixed-mode reverse rules (#125, D-022): the fields of a model, in their order, are the parameters of its exponent;
# the ForwardDiff extension evaluates `exponent_kernel(M)` once on dual numbers with one partial per field, one for T
# and one for the node, and its pullback is p̄_k = Σ_j real(conj(ȳ_j) ∂_k ψ_j). The ForwardDiff-Mooncake extension
# calls the same functions (stubs here, methods in the ForwardDiff extension).
model_parameters(m::FinancialMonteCarlo.HestonProcess) = (m.σ, m.σ₀, m.λ, m.κ, m.ρ, m.θ)
model_parameters(m::FinancialMonteCarlo.VarianceGammaProcess) = (m.σ, m.θ, m.κ)
function exponent_dual_forward end
function exponent_dual_pullback end
function exponent_node_cotangent end

function characteristic_exponent_i(imv, mcProcess::FinancialMonteCarlo.VarianceGammaProcess)
    σ = mcProcess.σ
    θ = mcProcess.θ
    κ = mcProcess.κ
    adj_σ = σ^2 * κ / 2
    adj_θ = θ * κ
    val_ = -inv(κ) * log(1 - imv * (imv * adj_σ + adj_θ))

    return val_
end
# The vectorised VG exponent: one broadcast of a scalar kernel on constants computed once from the fields, the form of
# the dual-number reverse rule (#125, ForwardDiff extension), which evaluates the same kernel on dual numbers.
exponent_constants(::Type{<:FinancialMonteCarlo.VarianceGammaProcess}, σ, θ, κ) = (σ^2 * κ / 2, θ * κ, inv(κ))
@inline @muladd variance_gamma_exponent(imv, adj_σ, adj_θ, inv_κ, T) = (-inv_κ * log(1 - imv * (imv * adj_σ + adj_θ))) * T
exponent_kernel(::Type{<:FinancialMonteCarlo.VarianceGammaProcess}) = variance_gamma_exponent
function characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.VarianceGammaProcess, T = true)
    return variance_gamma_exponent.(imv, exponent_constants(typeof(mcProcess), model_parameters(mcProcess)...)..., T)
end

function characteristic_exponent_i(imv, mcProcess::FinancialMonteCarlo.NormalInverseGaussianProcess)
    σ = mcProcess.σ
    θ = mcProcess.θ
    κ = mcProcess.κ
    adj_σ = σ^2 * κ
    adj_θ = 2 * θ * κ
    val_ = (1 - sqrt(1 - imv * (imv * adj_σ + adj_θ))) / κ

    return val_
end
function characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.NormalInverseGaussianProcess, T = true)
    σ = mcProcess.σ
    θ = mcProcess.θ
    κ = mcProcess.κ
    adj_σ = σ^2 * κ
    adj_θ = 2 * θ * κ
    val_ = @. ((1 - sqrt(1 - imv * (imv * adj_σ + adj_θ))) / κ) * T

    return val_
end

# Log of E[exp(imv * X_T)], where X_T is the driftless log price. It is linear in T for a Lévy process, which only needs the
# methods above; a process that is not Lévy defines these ones instead. The vectorised exponents above multiply by T
# inside their broadcast (the default `true` is exact): `.* T` after it made a second complex array per call (#111); the
# fallback below serves a Lévy process without that argument.
characteristic_exponent_i(imv, mcProcess::FinancialMonteCarlo.BaseProcess, T) = characteristic_exponent_i(imv, mcProcess) * T
characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.BaseProcess, T) = characteristic_exponent_vi(imv, mcProcess) .* T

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
    exp_γT = exp_or_zero(-γ * T)
    den = γ + β + (γ - β) * exp_γT
    return adj_κθ * ((β - γ) * T - 2 * log(den / (2 * γ))) + v0 * α * (1 - exp_γT) / den
end
characteristic_exponent_i(imv, mcProcess::FinancialMonteCarlo.HestonProcess, T) = heston_exponent(imv, heston_constants(mcProcess)..., T)
# The same constants from the fields (σ, σ₀, λ, κ, ρ, θ), for the dual-number rule (#125).
function exponent_constants(::Type{<:FinancialMonteCarlo.HestonProcess}, σ, σ₀, λ, κ, ρ, θ)
    σ² = σ^2
    return κ + λ, ρ * σ, σ², κ * θ / σ², σ₀^2
end
exponent_kernel(::Type{<:FinancialMonteCarlo.HestonProcess}) = heston_exponent
# γ is imaginary for a large real imv, the exponent is still real as long as E[exp(imv * X_T)] is finite.
function characteristic_exponent_i(imv::Real, mcProcess::FinancialMonteCarlo.HestonProcess, T)
    val_ = real(characteristic_exponent_i(complex(imv), mcProcess, T))
    # S is a martingale: this also covers γ = 0, when κ_s = ρσ
    isone(imv) && return zero(val_)
    return val_
end
# One fused broadcast of the scalar kernel (#111): the forward modes and Mooncake 5-17% faster on Heston smiles, a sixth
# of the memory; Enzyme reverse 2-10% slower. Zygote differentiates a broadcast of a kernel on complex numbers 10-13 times
# slower than its rules for the steps, so its rule below keeps the six broadcasts of characteristic_exponent_vi_steps.
characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.HestonProcess, T) = heston_exponent.(imv, heston_constants(mcProcess)..., T)
function characteristic_exponent_vi_steps(imv, mcProcess::FinancialMonteCarlo.HestonProcess, T)
    σ = mcProcess.σ
    σ² = σ^2
    v0 = mcProcess.σ₀^2
    κ_s = mcProcess.κ + mcProcess.λ
    adj_κθ = mcProcess.κ * mcProcess.θ / σ²
    ρσ = mcProcess.ρ * σ
    β = @. κ_s - ρσ * imv
    α = @. imv * (imv - 1)
    γ = @. sqrt_mod(β * β - σ² * α)
    exp_γT = @. exp_or_zero(-γ * T)
    den = @. γ + β + (γ - β) * exp_γT
    val_ = @. adj_κθ * ((β - γ) * T - 2 * log(den / (2 * γ))) + v0 * α * (1 - exp_γT) / den
    return val_
end

# A lazy argument (v * im + c) is evaluated with the vectorised exponent, in a loop of its own: faster than fusing the
# scalar exponent into the broadcast that uses it (measured on Merton without this method: LewisMethod(600, 20000) 0.95
# against 0.68 ms, FFTDensityInverter() 1.93 against 1.60 ms), at the cost of one array.
function Base.broadcasted(::S, ::typeof(characteristic_exponent_i), v::V, mcProcess, T) where {S <: Base.Broadcast.BroadcastStyle, V <: Base.Broadcast.Broadcasted}
    return characteristic_exponent_vi(v, mcProcess[], T[])
end
using ChainRulesCore: rrule_via_ad
function ChainRulesCore.rrule(config::RuleConfig{>:HasReverseMode}, ::typeof(characteristic_exponent_vi), v, model::FinancialMonteCarlo.HestonProcess, T)
    res, pb = ChainRulesCore.rrule_via_ad(config, characteristic_exponent_vi_steps, v, model, T)
    return res, ȳ -> (NoTangent(), Base.tail(pb(ȳ))...)
end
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
