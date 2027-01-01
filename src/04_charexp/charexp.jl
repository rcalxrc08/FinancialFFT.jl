# The characteristic exponents: log E[exp(z X_T)], X_T the driftless log price, as functions of a complex z (imv), so that the drift is the exponent at
# the real number 1. Every model is one formula (#182, D-039):
#   exponent_constants(model)            the numbers of the formula, from the parameters;
#   exponent_formula(model)              the function f(imv, constants..., T), with the functions of Base: one argument at a time;
#   value_and_partials(f, imv, constants..., T)   the value, and the derivatives in imv, in each constant and in T.
# The last one is branch-free (BranchFreeMath of FinancialToolbox), so the loop over a grid vectorizes, and it is the rule of every back-end: the exponent
# is holomorphic in each argument, so a tangent is the sum of the ∂ times the tangents, and a cotangent is conj(∂) times that of the result.
# The value and its derivatives share the exp, the log and the sqrt.

# The exponent of a Lévy process is that at the maturity 1 times T. `true` stands for 1: no product, which for a Taylor series is a loop and an array.
@inline times_maturity(ψ, T) = ψ * T
@inline times_maturity(ψ, ::Bool) = ψ

# The formulas have no @muladd: a grid of plain numbers or of ForwardDiff's duals takes value_and_partials, and for the other numbers a muladd saves nothing; with
# DualNumbers and HyperDualNumbers it took 10 to 15% more (Heston, Merton).

# The squares of the complex argument are products, imv * imv: Base's ^ on a complex of ReverseDiff's tracked reals promotes the exponent and fails converting
# it to an integer (the COS frequencies carry derivatives since #64).
@inline black_scholes_exponent(imv, a, T) = times_maturity(imv * imv * a, T)
exponent_formula(::FinancialMonteCarlo.BlackScholesProcess) = black_scholes_exponent
exponent_constants(p::FinancialMonteCarlo.BlackScholesProcess) = (p.σ^2 / 2,)
@inline function value_and_partials(::typeof(black_scholes_exponent), imv, a, T)
    ∂a = imv * imv * T
    return a * ∂a, 2 * a * T * imv, ∂a, a * (imv * imv)
end

@inline merton_exponent(imv, a, b, μ, λ, T) = times_maturity(a * (imv * imv) + λ * (exp_or_zero(imv * (b * imv + μ)) - 1), T)
exponent_formula(::FinancialMonteCarlo.MertonProcess) = merton_exponent
exponent_constants(p::FinancialMonteCarlo.MertonProcess) = (p.σ^2 / 2, p.σ_jump^2 / 2, p.μ_jump, p.λ)
@inline @muladd function value_and_partials(::typeof(merton_exponent), imv, a, b, μ, λ, T)
    imv² = imv * imv
    jump = exp_or_zero(BranchFreeMath.exp, b * imv² + μ * imv)
    λ_jump_T = (λ * T) * jump
    ∂T = a * imv² + λ * (jump - 1)
    return ∂T * T, (2 * a * T) * imv + λ_jump_T * (2 * b * imv + μ), T * imv², λ_jump_T * imv², λ_jump_T * imv, (jump - 1) * T, ∂T
end

@inline kou_exponent(imv, a, p, λ₊, λ₋, λ, T) = times_maturity(imv * (a * imv + λ * (p / (λ₊ - imv) - (1 - p) / (λ₋ + imv))), T)
exponent_formula(::FinancialMonteCarlo.KouProcess) = kou_exponent
exponent_constants(p::FinancialMonteCarlo.KouProcess) = (p.σ^2 / 2, p.p, p.λ₊, p.λ₋, p.λ)
@inline @muladd function value_and_partials(::typeof(kou_exponent), imv, a, p, λ₊, λ₋, λ, T)
    up, down = BranchFreeMath.divide(one(imv), λ₊ - imv), BranchFreeMath.divide(one(imv), λ₋ + imv)
    jumps = p * up - (1 - p) * down
    ∂λ₊, ∂λ₋ = -p * (up * up), (1 - p) * (down * down)
    imv_T = imv * T
    λ_imv_T = λ * imv_T
    line = a * imv + λ * jumps
    return line * imv_T, line * T + imv_T * (a - λ * (∂λ₊ - ∂λ₋)), imv * imv_T, λ_imv_T * (up + down), λ_imv_T * ∂λ₊, λ_imv_T * ∂λ₋, jumps * imv_T, line * imv
end

# log(1 - x) and 1 - sqrt(1 - x) of the exponents of Variance Gamma and NIG. At a real argument (the drift, the exponents of the
# range) x is small, κ times a number of order σ², and the difference from 1 loses its digits: in Float32 the drift had errors up to 23 and
# 27 eps, half an eps with these forms (D-033). A complex argument keeps the plain formulas: there the error is in the terms of a
# series, and the noise of the loss of a calibration did not get smaller with the other forms.
log_one_minus(x) = log(1 - x)
log_one_minus(x::Real) = log1p(-x)
one_minus_sqrt(x) = 1 - sqrt_mod(1 - x)
one_minus_sqrt(x::Real) = x / (1 + sqrt_mod(1 - x))

# In both a and b come with κ, and c is 1 / κ with the sign of the formula.
@inline variance_gamma_exponent(imv, a, b, c, T) = times_maturity(c * log_one_minus(imv * (imv * a + b)), T)
exponent_formula(::FinancialMonteCarlo.VarianceGammaProcess) = variance_gamma_exponent
exponent_constants(p::FinancialMonteCarlo.VarianceGammaProcess) = (p.σ^2 * p.κ / 2, p.θ * p.κ, -inv(p.κ))
@inline @muladd function value_and_partials(::typeof(variance_gamma_exponent), imv, a, b, c, T)
    w = 1 - imv * (imv * a + b)
    log_w = BranchFreeMath.log(w)
    c_log = c * log_w
    return subordinated_partials(c_log * T, -(c * T) * BranchFreeMath.divide(one(w), w), log_w * T, c_log, imv, a, b)
end
@inline normal_inverse_gaussian_exponent(imv, a, b, c, T) = times_maturity(c * one_minus_sqrt(imv * (imv * a + b)), T)
exponent_formula(::FinancialMonteCarlo.NormalInverseGaussianProcess) = normal_inverse_gaussian_exponent
exponent_constants(p::FinancialMonteCarlo.NormalInverseGaussianProcess) = (p.σ^2 * p.κ, 2 * p.θ * p.κ, inv(p.κ))
@inline @muladd function value_and_partials(::typeof(normal_inverse_gaussian_exponent), imv, a, b, c, T)
    root = BranchFreeMath.sqrt(1 - imv * (imv * a + b))
    c_root = c * (1 - root)
    return subordinated_partials(c_root * T, (c * T / 2) * BranchFreeMath.divide(one(root), root), (1 - root) * T, c_root, imv, a, b)
end
# The derivatives of a function of x = imv² a + imv b, from the one in x
@inline @muladd subordinated_partials(ψ, ∂x, ∂c, ∂T, imv, a, b) = ψ, ∂x * (2 * a * imv + b), ∂x * (imv * imv), ∂x * imv, ∂c, ∂T

# Formulation of Albrecher et al. ("The little Heston trap"), where the principal branches of sqrt and log are continuous.
# It is even in γ, and exp(-γ * T) does not overflow.
# Where exp(-γT) is below eps, with a margin of e⁻⁴ for the derivatives, 1 ± exp(-γT) is 1 to rounding: for one argument it is not
# computed, and neither is a product with it, a full one for a Taylor series or a hyper-dual number. The search of the number of terms of
# CosMethod(ε) is mostly there, since γ grows like the frequency.
@inline function heston_decayed(γ, T)
    γT = v_value_mod(real(γ)) * v_value_mod(T)
    return γT > 4 - log(eps(typeof(γT)))
end
@inline function heston_exponent(imv, κ_s, ρσ, σ², adj_κθ, v0, T)
    β = κ_s - ρσ * imv
    α = imv * (imv - 1)
    γ = sqrt_mod(β * β - σ² * α)
    heston_decayed(γ, T) && return adj_κθ * ((β - γ) * T - 2 * log((γ + β) / (2 * γ))) + v0 * α / (γ + β)
    exp_γT = exp_or_zero(-γ * T)
    den = γ + β + (γ - β) * exp_γT
    return adj_κθ * ((β - γ) * T - 2 * log(den / (2 * γ))) + (v0 * α) * (1 - exp_γT) / den
end
exponent_formula(::FinancialMonteCarlo.HestonProcess) = heston_exponent
# κ + λ, ρσ, σ², κθ / σ², v0
function exponent_constants(p::FinancialMonteCarlo.HestonProcess)
    σ² = p.σ^2
    return p.κ + p.λ, p.ρ * p.σ, σ², p.κ * p.θ / σ², p.σ₀^2
end
@inline @muladd function value_and_partials(::typeof(heston_exponent), imv, κ_s, ρσ, σ², adj_κθ, v0, T)
    β = κ_s - ρσ * imv
    α = imv * (imv - 1)
    γ = BranchFreeMath.sqrt(β * β - σ² * α)
    exp_γT = exp_or_zero(BranchFreeMath.exp, -γ * T)
    den = γ + β + (γ - β) * exp_γT
    inv_den, inv_γ = BranchFreeMath.divide(one(γ), den), BranchFreeMath.divide(one(γ), γ)
    ratio = (1 - exp_γT) * inv_den
    line = (β - γ) * T - 2 * BranchFreeMath.log(den * inv_γ / 2)
    v0α = v0 * α
    ∂den = -(2 * adj_κθ + v0α * ratio) * inv_den
    # the derivative in exp(-γT), whose own are -T exp(-γT) in γ and -γ exp(-γT) in T
    ∂exp = (∂den * (γ - β) - v0α * inv_den) * exp_γT
    ∂γ = adj_κθ * (2 * inv_γ - T) + ∂den * (1 + exp_γT) - ∂exp * T
    ∂β = adj_κθ * T + ∂den * (1 - exp_γT)
    # γ² = β² - σ² α
    half_∂γ² = ∂γ * inv_γ / 2
    ∂κ_s = ∂β + 2 * β * half_∂γ²
    ∂α = v0 * ratio - σ² * half_∂γ²
    return adj_κθ * line + v0α * ratio, (2 * imv - 1) * ∂α - ρσ * ∂κ_s, ∂κ_s, -imv * ∂κ_s, -α * half_∂γ², line, α * ratio, adj_κθ * (β - γ) - ∂exp * γ
end

# LogNormalMixture: the log price at T has a mixture of normal laws, so the exponent is log(Σⱼ wⱼ exp(vⱼ c)), c = z (z - 1) T / 2, vⱼ the variances. The drift of each
# law is in it, as in Heston's: it is 0 at z = 1. The term with the largest modulus is taken out of the sum, so that no exponential overflows: that of the
# smallest variance where Re c < 0, of the largest elsewhere. It cancels in the derivatives. The numbers are the weights, the variances and T.
# The functions given to map are marked @inline: Julia keeps a large one as a call, and the loop over a grid is then scalar, 6 times slower.
@inline mixture_parts(numbers::Vararg{Any, N}) where {N} = (n = (N - 1) ÷ 2; (ntuple(j -> numbers[j], Val(n)), ntuple(j -> numbers[n + j], Val(n)), numbers[N]))
@inline dominant_variance(variances, c) = ifelse(v_value_mod(real(c)) < 0, min(variances...), max(variances...))
@inline @muladd function mixture_exponent(imv, numbers::Vararg{Any, N}) where {N}
    weights, variances, T = mixture_parts(numbers...)
    c = imv * (imv - 1) * (T / 2)
    v0 = dominant_variance(variances, c)
    return v0 * c + log(sum(map((w, v) -> (@inline; w * exp_or_zero((v - v0) * c)), weights, variances)))
end
exponent_formula(::FinancialMonteCarlo.LogNormalMixture) = mixture_exponent
exponent_constants(p::FinancialMonteCarlo.LogNormalMixture) = (FinancialMonteCarlo.mixture_weights(p)..., map(η -> η^2, p.η)...)
@inline @muladd function value_and_partials(::typeof(mixture_exponent), imv, numbers::Vararg{Any, N}) where {N}
    weights, variances, T = mixture_parts(numbers...)
    α = imv * (imv - 1) / 2
    c = α * T
    v0 = dominant_variance(variances, c)
    exponentials = map(v -> (@inline; exp_or_zero(BranchFreeMath.exp, (v - v0) * c)), variances)
    total = sum(map(*, weights, exponentials))
    inv_total = BranchFreeMath.divide(one(total), total)
    ∂weights = map(e -> e * inv_total, exponentials)
    ∂variances = map((w, ∂w) -> w * ∂w * c, weights, ∂weights)
    ∂c = sum(map((w, v, ∂w) -> w * v * ∂w, weights, variances, ∂weights))
    return v0 * c + BranchFreeMath.log(total), ∂c * (2 * imv - 1) * (T / 2), ∂weights..., ∂variances..., ∂c * α
end

const LevyFormula = Union{FinancialMonteCarlo.BlackScholesProcess, FinancialMonteCarlo.MertonProcess, FinancialMonteCarlo.KouProcess, FinancialMonteCarlo.VarianceGammaProcess, FinancialMonteCarlo.NormalInverseGaussianProcess}
# not linear in T
const MaturityFormula = Union{FinancialMonteCarlo.HestonProcess, FinancialMonteCarlo.LogNormalMixture}
const EXPONENT_FORMULAS = (black_scholes_exponent, merton_exponent, kou_exponent, variance_gamma_exponent, normal_inverse_gaussian_exponent, heston_exponent, mixture_exponent)

# One argument: the formula with the functions of Base, faster than the branch-free ones for a single number. With a rule in every back-end.
# Vararg{Any, N} and not numbers...: Julia compiles a function that only passes on its numbers... once for all types, and the loop was 4 times slower.
@inline exponent_at(f::F, imv, numbers::Vararg{Any, N}) where {F, N} = exponent_of_type(promote_type(real(typeof(imv)), map(typeof, numbers)...), f, imv, numbers...)
# by the type of all the numbers: the ForwardDiff extension has a method for its duals
@inline exponent_of_type(::Type, f::F, imv, numbers::Vararg{Any, N}) where {F, N} = f(imv, numbers...)
# One argument of a grid
@inline exponent_lane(f::F, imv, numbers::Vararg{Any, N}) where {F, N} = exponent_at(f, imv, numbers...)
@inline exponent_lane(f::F, imv::Complex{<:PlainFloat}, numbers::Vararg{Union{PlainFloat, Integer}, N}) where {F, N} = first(value_and_partials(f, imv, numbers...))
# The exponent of a model and a maturity without their derivatives, a function of the argument, for the loops of the choice of a size (truncation_frequency_bound),
# which is a constant for differentiation. exponent_of_values(model, T) is below, with the types of the models.
struct ExponentOfValues{F, N}
    formula::F
    numbers::N
end
@inline (e::ExponentOfValues)(imv) = exponent_lane(e.formula, imv, e.numbers...)
# A grid: in a function of its own, for its rule
exponent_values(f::F, imv, numbers::Vararg{Any, N}) where {F, N} = exponent_lane.(f, imv, numbers...)

# characteristic_exponent_i(imv, process[, T]) is the exponent at one argument, characteristic_exponent_vi that of a grid. For a Lévy process it is linear in T,
# and only the methods without T are needed: the fallbacks below serve the process of a user.
characteristic_exponent_i(imv, mcProcess::LevyFormula) = exponent_at(exponent_formula(mcProcess), imv, exponent_constants(mcProcess)..., true)
characteristic_exponent_vi(imv, mcProcess::LevyFormula, T = true) = exponent_values(exponent_formula(mcProcess), imv, exponent_constants(mcProcess)..., T)
characteristic_exponent_i(imv, mcProcess::FinancialMonteCarlo.LevyProcess, T) = characteristic_exponent_i(imv, mcProcess) * T
characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.LevyProcess, T) = characteristic_exponent_vi(imv, mcProcess) .* T
# A model of a user defines the exponent at one argument, and no form for a grid (#211). In a closure: the broadcast of characteristic_exponent_i over a lazy grid
# comes back to characteristic_exponent_vi, see the method of Base.broadcasted below.
characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.BaseProcess) = (z -> characteristic_exponent_i(z, mcProcess)).(imv)
characteristic_exponent_vi(imv, mcProcess::FinancialMonteCarlo.BaseProcess, T) = (z -> characteristic_exponent_i(z, mcProcess, T)).(imv)

exponent_of_values(model::Union{LevyFormula, MaturityFormula}, T) = ExponentOfValues(exponent_formula(model), (map(v_value_mod, exponent_constants(model))..., v_value_mod(T)))
exponent_of_values(model, T) = imv -> (ψ = characteristic_exponent_i(imv, model, T); complex(v_value_mod(real(ψ)), v_value_mod(imag(ψ))))

characteristic_exponent_vi(imv, mcProcess::MaturityFormula, T) = exponent_values(exponent_formula(mcProcess), imv, exponent_constants(mcProcess)..., T)
characteristic_exponent_i(imv, mcProcess::MaturityFormula, T) = exponent_at(exponent_formula(mcProcess), imv, exponent_constants(mcProcess)..., T)
# γ is imaginary for a large real imv, the exponent is still real as long as E[exp(imv * X_T)] is finite.
function characteristic_exponent_i(imv::Real, mcProcess::FinancialMonteCarlo.HestonProcess, T)
    val_ = real(characteristic_exponent_i(complex(imv), mcProcess, T))
    # S is a martingale: this also covers γ = 0, when κ_s = ρσ
    isone(imv) && return zero(val_)
    return val_
end

argument_cotangent(partials, ψ̄) = conj(partials[2]) * ψ̄
number_cotangents(partials, ψ̄) = map(∂ -> real(conj(∂) * ψ̄), Base.tail(Base.tail(partials)))
# One argument (the drift and the exponents of the truncation range), with the partials too: in Zygote.hessian the numbers are dual, and Zygote cannot
# differentiate the method of the ForwardDiff extension, which builds its result as a Dual. At a real argument the value is that of the
# formula, which keeps the digits that the difference from 1 loses.
function ChainRulesCore.rrule(::typeof(exponent_at), f::F, imv::Number, numbers::Vararg{Number}) where {F}
    partials = value_and_partials(f, imv, numbers...)
    function exponent_at_pullback(ψ̄_)
        ψ̄ = ChainRulesCore.unthunk(ψ̄_)
        return NoTangent(), NoTangent(), argument_cotangent(partials, ψ̄), number_cotangents(partials, ψ̄)...
    end
    return imv isa Real ? exponent_at(f, imv, numbers...) : first(partials), exponent_at_pullback
end
function ChainRulesCore.rrule(::typeof(exponent_values), f::F, imv, numbers::Vararg{Number, N}) where {F, N}
    ψ, partials = grid_partials(f, imv, numbers...)
    function exponent_values_pullback(ψ̄_)
        ψ̄ = ChainRulesCore.unthunk(ψ̄_)
        x̄, sums = grid_cotangents(partials, ψ̄, Val(N))
        return NoTangent(), NoTangent(), x̄, sums...
    end
    return ψ, exponent_values_pullback
end
# The values, and the partials of every node: an array of tuples, and the sums of every number in one pass, as a tuple
function grid_partials(f::F, imv, numbers::Vararg{Any, N}) where {F, N}
    partials = value_and_partials.(f, imv, numbers...)
    return first.(partials), partials
end
function grid_cotangents(partials, ψ̄, ::Val{N}) where {N}
    zero_sum = zero(real(first(eltype(partials).parameters)))
    sums = mapreduce(identity, (a, b) -> map(+, a, b), Broadcast.instantiate(Broadcast.broadcasted(number_cotangents, partials, ψ̄)); init = ntuple(_ -> zero_sum, Val(N)))
    return argument_cotangent.(partials, ψ̄), sums
end
# On the host a matrix with a column for each: a loop that stores tuples does not vectorize, and took up to 4 times longer
function grid_partials(f::F, imv::Vector{Complex{T}}, numbers::Vararg{Union{PlainFloat, Integer}, N}) where {F, T <: PlainFloat, N}
    R = Complex{promote_type(T, map(typeof, numbers)...)}
    ψ, partials = Vector{R}(undef, length(imv)), Matrix{R}(undef, length(imv), N + 1)
    @inbounds @simd ivdep for i in eachindex(imv)
        at_node = value_and_partials(f, imv[i], numbers...)
        ψ[i] = at_node[1]
        ntuple(k -> (@inbounds partials[i, k] = at_node[k+1]; nothing), Val(N + 1))
    end
    return ψ, partials
end
grid_cotangents(partials::Matrix, ψ̄, ::Val{N}) where {N} = conj.(view(partials, :, 1)) .* ψ̄, ntuple(k -> column_cotangent(partials, k + 1, ψ̄), Val(N))
function column_cotangent(partials, k, ψ̄)
    s = zero(real(eltype(partials)))
    @inbounds @simd for i in eachindex(ψ̄)
        ∂, c = partials[i, k], ψ̄[i]
        s += @muladd(real(∂) * real(c) + imag(∂) * imag(c))
    end
    return s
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
