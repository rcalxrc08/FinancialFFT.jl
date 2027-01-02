# Truncation range of the COS method, computed from a Chernoff bound on the tails of the log-price.

# An exponent that counts its evaluations, to bound the cost of the search.
mutable struct CountingExponent{E}
    exponent::E
    evaluations::Int
end
(e::CountingExponent)(s) = (e.evaluations += 1; e.exponent(s))
FinancialFFT.complex_step(s, e::CountingExponent) = FinancialFFT.complex_step(s, e.exponent)
FinancialFFT.exponential_moment_bound(e::CountingExponent) = FinancialFFT.exponential_moment_bound(e.exponent)

# The range for the tail probability epss on each side, in the two steps of CosMethod: the optima, constants, and the range at them. Not through the public
# compute_chernorff_limits, whose tail probability is fixed: a bound against closed forms and a grid search is what no price can isolate (#140).
function tail_range(model, T, epss, drift, toll = sqrt(eps()))
    log_epss = log(epss)
    return FinancialFFT.chernoff_range(model, T, drift, log_epss, FinancialFFT.chernoff_optima(model, T, log_epss, 1.0, toll)...)
end

@testset "Chernoff extrema" begin
    epss = 1e-12
    S0, r, d, K = 100.0, 0.02, 0.01, 100.0
    @testset "Black Scholes closed formula, T = $T" for T in (0.05, 0.5, 1.1, 5.0)
        sigma = 0.2
        model = BlackScholesProcess(sigma)
        drift = (r - d) * T + log(S0 / K)
        driftT = drift - FinancialFFT.characteristic_exponent_i(1, model) * T
        # P(X - driftT > x) ≤ exp(σ²Ts²/2 - sx), minimized over s and set equal to epss
        half_width = sigma * sqrt(-2 * T * log(epss))
        a, b = tail_range(model, T, epss, drift)
        @test abs(a - (driftT - half_width)) < 1e-8
        @test abs(b - (driftT + half_width)) < 1e-8
    end
    # Merton with large jumps: the Gaussian guess from s = 1 overflows the exponent at short maturities
    @testset "$name, T = $T" for (name, model) in vcat(model_cases(), ["Merton, large jumps" => MertonProcess(0.2, 5.0, 0.0, 0.1)]), T in (0.001, 0.01, 0.05, 1.1)
        drift = (r - d) * T + log(S0 / K)
        driftT = drift - FinancialFFT.characteristic_exponent_i(1, model, T)
        a, b = tail_range(model, T, epss, drift)
        @test a < drift < b
        # the optimum is admissible (below the exponential moment bound) and matches a grid search over the admissible s
        @testset "mul = $mul" for mul in (-1, 1)
            log_epss = log(epss)
            bound = FinancialFFT.exponential_moment_bound(model, mul, T)
            t_opt = mul * ((mul == 1 ? b : a) - driftT)
            grid = exp.(range(log(1e-2), log(min(bound, 1e4) * (1 - 1e-9)), length = 10^5))
            t_grid = minimum(s -> FinancialFFT.compute_ts(s, model, T, log_epss, mul), grid)
            @test t_opt > 0
            @test t_opt <= t_grid * (1 + 1e-6)
        end
    end
    # Issue #38: Brent's method to a relative tolerance sqrt(eps) on s gives the endpoints of a solve to 1e-14, since t is
    # flat at its minimum, and any s gives a valid bound: never narrower than the tight one beyond rounding.
    @testset "Tolerance and cost of the search, $name, T = $T" for (name, model) in vcat(["BlackScholes" => BlackScholesProcess(0.2)], model_cases()), T in (1e-3, 0.01, 0.25, 1.0, 10.0)
        a, b = FinancialFFT.compute_chernorff_limits(model, r * T, d * T, T)
        epss_range = FinancialFFT.scaled_tolerance(Float64, 1e-14)
        a_tight, b_tight = tail_range(model, T, epss_range, (r - d) * T, 1e-14)
        @test abs(a - a_tight) <= 1e-10 * abs(a_tight)
        @test abs(b - b_tight) <= 1e-10 * abs(b_tight)
        @test a <= a_tight + 1e-12 * abs(a_tight)
        @test b >= b_tight - 1e-12 * abs(b_tight)
        # the bisection it replaced took 102-115 evaluations of the exponent per range
        evaluations = sum((-1, 1)) do mul
            exponent = CountingExponent(FinancialFFT.TailExponent(model, T, mul), 0)
            FinancialFFT.chernoff_optimum(exponent, log(epss_range), 1.0, sqrt(eps()))
            exponent.evaluations
        end
        @test evaluations <= 30
    end
    # The wider side of the range is the heavier tail. The models above are too symmetric to tell the two endpoints apart.
    @testset "Skewed models, $name" for (name, model) in ("VarianceGamma" => VarianceGammaProcess(0.12, -0.3, 0.5), "Kou" => KouProcess(0.2, 5.0, 0.1, 50.0, 3.0), "Heston" => HestonProcess(1.0, 0.2, 0.0, 1.5, -0.9, 0.04))
        T = 1.0
        driftT = -FinancialFFT.characteristic_exponent_i(1, model, T)
        a, b = tail_range(model, T, epss, 0.0)
        @test driftT - a > b - driftT
        # each endpoint is the tightest of the bounds exp(T ψ(mul * s) - s * t) on its own tail, with mul = 1 the upper one
        for (mul, x) in ((-1, a), (1, b)), s in (0.1, 0.5, 0.99) .* min(FinancialFFT.exponential_moment_bound(model, mul, T), 1.0)
            @test FinancialFFT.characteristic_exponent_i(mul * s, model, T) - s * mul * (x - driftT) >= log(epss) - 1e-9
        end
    end
    @testset "Exponential moment bounds" begin
        @test FinancialFFT.exponential_moment_bound(BlackScholesProcess(0.2), 1) == Inf
        kou = KouProcess(0.2, 5.0, 0.3, 30.0, 20.0)
        @test FinancialFFT.exponential_moment_bound(kou, 1) == 30.0
        @test FinancialFFT.exponential_moment_bound(kou, -1) == 20.0
        # the argument of the log (VG) and of the sqrt (NIG) vanishes at the bound
        for mul in (-1, 1)
            σ, θ, κ = 0.2, 0.03, 0.01
            s = mul * FinancialFFT.exponential_moment_bound(VarianceGammaProcess(σ, θ, κ), mul)
            @test abs(1 - s * (s * σ^2 * κ / 2 + θ * κ)) < 1e-12
            s = mul * FinancialFFT.exponential_moment_bound(NormalInverseGaussianProcess(σ, θ, κ), mul)
            @test abs(1 - s * (s * σ^2 * κ + 2 * θ * κ)) < 1e-12
        end
        # the moments of Heston explode at the maturity T when s is at the bound, and the bound shrinks as T grows
        σ, σ₀, λ, κ, ρ, θ = 0.3, 0.2, 0.0, 1.5, -0.7, 0.04
        heston = HestonProcess(σ, σ₀, λ, κ, ρ, θ)
        @testset "Heston, mul = $mul, T = $T" for mul in (-1, 1), T in (0.5, 2.0)
            s = FinancialFFT.exponential_moment_bound(heston, mul, T)
            @test FinancialFFT.heston_explosion_rate(mul * s, κ + λ, ρ * σ, σ^2) ≈ 1 / T rtol = 1e-8
            @test FinancialFFT.exponential_moment_bound(heston, mul, 2 * T) < s
            @test isfinite(FinancialFFT.characteristic_exponent_i(mul * s * (1 - 1e-6), heston, T))
        end
        # in the float type of the model and the maturity, on the finite side of the Float64 root (#159)
        @testset "Heston, $M model and $D maturity" for (M, D) in ((Float32, Float32), (Float32, Float64), (Float64, Float32)), mul in (-1, 1)
            s = @inferred FinancialFFT.exponential_moment_bound(HestonProcess(M(σ), M(σ₀), M(λ), M(κ), M(ρ), M(θ)), mul, D(0.5))
            @test s isa promote_type(M, D)
            exact = FinancialFFT.exponential_moment_bound(heston, mul, 0.5)
            @test exact * (1 - 2e-3) < s < exact * (1 + 1e-6)
        end
        # with ρ = 1 the discriminant stays positive: the upper moments explode and the lower ones never do
        σ, κ, ρ = 1.0, 0.5, 1.0
        perfect_correlation = HestonProcess(σ, σ₀, 0.0, κ, ρ, θ)
        s = FinancialFFT.exponential_moment_bound(perfect_correlation, 1, 0.5)
        @test FinancialFFT.heston_explosion_rate(s, κ, ρ * σ, σ^2) ≈ 2 rtol = 1e-8
        @test FinancialFFT.exponential_moment_bound(perfect_correlation, -1, 0.5) == Inf
    end
end

# BigFloat central differences at two step sizes validate the real Heston derivative independently of the complex step.
function big_heston_derivative(model, T, mul, s)
    setprecision(BigFloat, 256) do
        model_big = HestonProcess((BigFloat(getfield(model, i)) for i = 1:fieldcount(typeof(model)))...)
        s_big = BigFloat(s)
        κ(x) = FinancialFFT.characteristic_exponent_i(BigFloat(mul) * x, model_big, BigFloat(T))
        h = BigFloat("1e-30") * max(one(s_big), abs(s_big))
        d1 = (κ(s_big + h) - κ(s_big - h)) / (2h)
        h /= 100
        d2 = (κ(s_big + h) - κ(s_big - h)) / (2h)
        @test abs(d2 - d1) < BigFloat("1e-30")
        return Float64(d2)
    end
end

@testset "Heston complex-step derivative" begin
    model = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04)
    T, epss = 0.001, 1e-12
    for mul in (-1, 1)
        exponent = FinancialFFT.TailExponent(model, T, mul)
        s = FinancialFFT.chernoff_optimum(exponent, log(epss), 1.0, sqrt(eps()))
        z = mul * s
        β = model.κ + model.λ - model.ρ * model.σ * z
        α = z * (z - 1)
        @test β^2 - model.σ^2 * α < 0

        derivative = big_heston_derivative(model, T, mul, s)
        h = FinancialFFT.complex_step(s, exponent)
        dκ_sqrt = imag(exponent(s + im * h)) / h
        dκ_eps = imag(exponent(s + im * eps(s))) / eps(s)
        @test isapprox(dκ_sqrt, derivative; rtol = 2e-6)
        @test abs(dκ_eps - derivative) > 0.1 * abs(derivative)
    end
    a, b = tail_range(model, T, epss, 0.0)
    @test isapprox(a, -0.050048369825669285; rtol = 1e-7)
    @test isapprox(b, 0.04423863426080821; rtol = 1e-7)
end

@testset "common Chernoff complex step, $name" for (name, model) in vcat(["BlackScholes" => BlackScholesProcess(0.2)], model_cases())
    exponent = FinancialFFT.TailExponent(model, 1.0, 1)
    @test FinancialFFT.complex_step(2.0, exponent) == sqrt(eps(2.0))
end

@testset "Heston gamma-zero complex step" begin
    model = HestonProcess(1.0, 0.2, 0.0, 0.5, 0.5, 0.04) # κ + λ = ρσ at s = 1
    T, mul = 0.1, 1
    exponent = FinancialFFT.TailExponent(model, T, mul)
    bound = FinancialFFT.exponential_moment_bound(model, mul, T)
    @test bound * (1 - sqrt(eps())) / 2 > 1
    @test isfinite(FinancialFFT.chernoff_g(1.0, exponent)) # s_min = 1 is the search's first evaluation
    s_opt = FinancialFFT.chernoff_optimum(exponent, log(1e-12), 1.0, sqrt(eps()))
    @test isfinite(s_opt) && s_opt > 1
    derivative = big_heston_derivative(model, T, mul, 1.0)
    h = FinancialFFT.complex_step(1.0, exponent)
    dκ = imag(exponent(1.0 + im * h)) / h
    @test isapprox(dκ, derivative; rtol = 2e-6)
end

# The range at constant optima (chernoff_optima, then chernoff_range) is differentiable, and its derivative is that of the
# bound minimised again at every parameter, since t'(s*) = 0: what CosMethod differentiates (#64, D-016).
@testset "derivative of the range at constant optima, $name" for (name, model_of) in ("Black Scholes" => (σ -> BlackScholesProcess(σ)), "Heston" => (σ -> HestonProcess(σ, 0.2, 0.0, 1.5, -0.7, 0.04)), "NIG" => (σ -> NormalInverseGaussianProcess(σ, -0.1, 0.2)))
    T, epss, drift, σ = 0.5, 1e-12, 0.01, 0.3
    function width(x)
        a, b = tail_range(model_of(x[1]), T, epss, drift)
        return b - a
    end
    h = 1e-6
    fd = (width([σ + h]) - width([σ - h])) / 2h
    @test abs(only(ForwardDiff.gradient(width, [σ])) - fd) < 1e-6 * abs(fd)
    @test abs(only(only(Zygote.gradient(width, [σ]))) - fd) < 1e-6 * abs(fd)
    @test abs(only(mooncake_gradient(width, [σ])) - fd) < 1e-6 * abs(fd)
end

# The second derivatives of a CosMethod price with few terms, where the price depends on the range: they need the optima of the
# range to move with the parameters (FinancialCalibrator.jl#88). ForwardDiff's Hessian in every parameter
# of the model against central differences of its gradient, on each side of the money, with ForwardDiff inside Mooncake too.
@testset "second derivatives with few terms, $name" for (name, model_of, x, N) in (("NIG", x -> NormalInverseGaussianProcess(x...), [0.16, -0.32, 0.27], 64), ("Variance Gamma", x -> VarianceGammaProcess(x...), [0.16, -0.3, 0.27], 64), ("Heston", x -> HestonProcess(x[1], x[2], 0.0, x[3], x[4], x[5]), [1.142757, 0.2078264, 6.101544, -0.691862, 0.05224394], 32), ("Kou", x -> KouProcess(x...), [0.12, 1.5, 0.3, 20.0, 9.0], 32), ("Merton", x -> MertonProcess(x...), [0.12, 0.75, -0.18, 0.12], 16))
    price(y, maturities) = sum(T -> sum(pricer(model_of(y), Underlying(100.0, 0.01), ZeroRate(0.02), CosMethod(N), FinancialMonteCarlo.EuropeanOptionSmile(T, [80.0, 100.0, 115.0], [false, true, true]))), maturities)
    hessian(maturities) = ForwardDiff.hessian(y -> price(y, maturities), x)
    step(i, h) = [j == i ? h * max(abs(x[i]), 0.1) : 0.0 for j in eachindex(x)]
    function differences(maturities)
        gradient(y) = ForwardDiff.gradient(z -> price(z, maturities), y)
        return reduce(hcat, [(gradient(x + step(i, 1e-5)) - gradient(x - step(i, 1e-5))) / (2e-5 * max(abs(x[i]), 0.1)) for i in eachindex(x)])
    end
    # a week to four years; at two days the optimum of NIG is 1e-7 below its exponential moment bound (relative), and terms of 6e8 leave 1e2
    maturities = (0.02, 0.1, 0.5, 1.5, 4.0)
    H = hessian(maturities)
    @test H ≈ differences(maturities) rtol = 1e-6
    @test hessian(0.005) ≈ differences(0.005) rtol = 1e-3
    # another back-end outside: one level of dual numbers is enough
    direction = ones(length(x))
    @test mooncake_gradient(y -> ForwardDiff.derivative(t -> price(y + t * direction, maturities), 0.0), x) ≈ H * direction rtol = 1e-8
end

# A Float32 model with one Float64 parameter: the search gives a Float64 optimum and a Float32 exponential moment bound.
@testset "Float32 Heston, λ in $L" for L in (Float32, Float64)
    x = [0.3, 0.2, 1.5, -0.7, 0.04]
    price(y, FT, λ) = sum(pricer(HestonProcess(y[1], y[2], λ, y[3], y[4], y[5]), Underlying(FT(100), FT(0.01)), ZeroRate(FT(0.02)), CosMethod(256), FinancialMonteCarlo.EuropeanOptionSmile(FT(1), FT[80, 100, 115], [false, true, true])))
    price_64(y) = price(y, Float64, 0.0)
    price_32(y) = price(y, Float32, zero(L))
    @test price_32(Float32.(x)) ≈ price_64(x) rtol = 1e-4
    @test ForwardDiff.gradient(price_32, Float32.(x)) ≈ ForwardDiff.gradient(price_64, x) rtol = 1e-3
    # The optimum moves with dual parameters (D-025): in Float32 the slope it divides by can be rounding, and at this model of large volatility of the
    # variance it was negative or zero: a range with other values than with floats, no size for the tolerance, or NaN prices (#168)
    @testset "The range with dual numbers, Float32, T = $T" for T in (0.5f0, 1.0f0, 1.5f0, 2.0f0)
        und = Underlying(10514.2f0, 0.0266f0)
        strikes = collect(range(0.6f0 * und.S0, 1.6f0 * und.S0; length = 100))
        smile = FinancialMonteCarlo.EuropeanOptionSmile(T, strikes, strikes .> und.S0)
        parameters = (7.5349846f0, 0.7356252f0, 0.0f0, 0.14235678f0, -0.9973077f0, 0.24036321f0)
        duals = ntuple(j -> ForwardDiff.Dual(parameters[j], ntuple(k -> Float32(j == k), 6)), 6)
        @testset "$method" for method in (CosMethod(1.0f-3), CosMethod(1024))
            prices = pricer(HestonProcess(parameters...), und, ZeroRate(0.0f0), method, smile)
            # not ≈ with norm: Julia 1.13.4 measures the difference with the Euclidean norm whatever the keyword (JuliaLang/LinearAlgebra.jl#1675)
            @test maximum(abs, ForwardDiff.value.(pricer(HestonProcess(duals...), und, ZeroRate(0.0f0), method, smile)) - prices) <= 1.0f-4 * und.S0
        end
    end
end
