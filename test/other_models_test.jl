# Models without a closed formula: every method is compared with LewisMethod, which matches
# blsprice / blsbin to machine precision in Black Scholes. COS and Lewis agree to ~1e-13 on Kou, VG and NIG.
@testset "Other models vs LewisMethod" begin
    S0, r, d, T = 100.0, 0.02, 0.01, 1.0
    und = Underlying(S0, d)
    reference_method = LewisMethod(600.0, 20000)
    # (method, tolerance for EuropeanOption, tolerance for BinaryEuropeanOption)
    methods = ["CosMethod" => (CosMethod(2^12), 1e-5, 1e-5), "CarrMadanLewisMethod" => (CarrMadanLewisMethod(600.0, 13), 1e-9, 1e-9), "CarrMadanMethod" => (CarrMadanMethod(600.0, 13), 1e-9, 1e-9), "FFTDensityInverter" => (FFTDensityInverter(), 1e-6, 1e-6), "CosDensityMethod" => (CosDensityMethod(), 1e-6, 1e-6)]
    for (model_name, model) in model_cases(), (method_name, (method, toll_eu, toll_bin)) in methods
        @testset "$model_name $method_name" begin
            for K in (90.0, 100.0, 110.0)
                for (opt, toll) in ((EuropeanOption(T, K), toll_eu), (EuropeanOption(T, K, false), toll_eu), (BinaryEuropeanOption(T, K), toll_bin), (BinaryEuropeanOption(T, K, false), toll_bin))
                    reference = pricer(model, und, ZeroRate(r), reference_method, opt)
                    test_within(() -> abs(pricer(model, und, ZeroRate(r), method, opt) - reference), toll)
                end
            end
        end
    end
    # Value, gradient and Hessian in S0 and r. The density of these models has nodes with a value of exactly zero.
    δS0, δr = taylorn_variables("δS0 δr"; order = 2)
    opt = EuropeanOption(T, 105.0)
    @testset "TaylorN $(first(case)) $method_name" for (i, case) in enumerate(model_cases()), (method_name, (method, _, _)) in methods
        model = last(model_cases()[i])
        und_δ = Underlying(S0 + δS0, d)
        reference = pricer(model, und_δ, ZeroRate(r + δr), reference_method, opt)
        @test max_abs_diff(pricer(model, und_δ, ZeroRate(r + δr), method, opt), reference) < 1e-3
    end
end

# A mixture of lognormals is not a Lévy process either: E[exp(z X_T)] is the weighted sum of those of its components, so the exponent is the
# logarithm of a sum at each maturity. The prices are the same weighted sum of blsprice / blsbin.
@testset "LogNormalMixture vs closed form" begin
    S0, r, d, Ks = 100.0, 0.02, 0.01, [60.0, 90.0, 100.0, 115.0, 160.0]
    und, zero_rate = Underlying(S0, d), ZeroRate(r)
    mixtures = ["two components" => (LogNormalMixture((0.15, 0.3), (0.6,)), (0.15, 0.3), (0.6, 0.4)), "one far from the others" => (LogNormalMixture((0.05, 0.8, 0.2), (0.3, 0.3)), (0.05, 0.8, 0.2), (0.3, 0.3, 0.4))]
    methods = (LewisMethod(600.0, 20000), LewisMethod(1e-9), CosMethod(2^13), CosMethod(1e-9), CarrMadanLewisMethod(600.0, 14), CarrMadanMethod(1e-9), FFTDensityInverter(16, 2^12), CosDensityMethod(2^10, 2^12), ControlVariate(LewisMethod(200.0, 4001)))
    @testset "$name, T = $T, $(nameof(typeof(method)))" for (name, (model, σs, weights)) in mixtures, T in (0.25, 1.0, 5.0), method in methods
        closed_form(f, iscall) = sum(w .* f.(S0, Ks, r, T, σ, d, iscall) for (w, σ) in zip(weights, σs))
        for iscall in (true, false)
            isbs = fill(iscall, length(Ks))
            @test maximum(abs, pricer(model, und, zero_rate, method, EuropeanOptionSmile(T, Ks, isbs)) - closed_form(blsprice, iscall)) < 1e-6
            @test maximum(abs, pricer(model, und, zero_rate, method, BinaryEuropeanOptionSmile(T, Ks, isbs)) - closed_form(blsbin, iscall)) < 1e-6
        end
    end
    @testset "Exponent" begin
        model = LogNormalMixture((0.05, 0.8, 0.2), (0.3, 0.3))
        # E[S_T] is the forward: exactly 0 at one, so that the drift correction adds no rounding
        @test FinancialFFT.characteristic_exponent_i(1.0, model, 1.3) == 0
        zs = 0.5 .+ range(0.0, 200.0, length = 101) .* im
        scalar = [FinancialFFT.characteristic_exponent_i(z, model, 1.3) for z in zs]
        @test maximum(abs, exp.(FinancialFFT.characteristic_exponent_vi(zs, model, 1.3)) - exp.(scalar)) < 1e-14
        # far on the real axis, where the exponentials of the variances overflow: the largest one is taken out of the sum
        @test FinancialFFT.characteristic_exponent_i(100.0, model, 1.0) ≈ 0.64 * 100 * 99 / 2 + log(0.3)
        # equal components are Black–Scholes, whose exponent is without the drift
        same, bs, z = LogNormalMixture((0.2, 0.2), (0.4,)), BlackScholesProcess(0.2), 0.5 + 3.0im
        @test FinancialFFT.characteristic_exponent_i(z, same, 2.0) ≈ 2 * (FinancialFFT.characteristic_exponent_i(z, bs) - z * FinancialFFT.characteristic_exponent_i(1.0, bs))
    end
end

# Heston is not a Lévy process: its exponent is nonlinear in T. The reference is a direct integration of the Riccati equations.
@testset "Heston characteristic exponent" begin
    function riccati_exponent(z, σ, σ₀, λ, κ, ρ, θ, T; n = 5000)
        β = κ + λ - ρ * σ * z
        f(D) = σ^2 / 2 * D^2 - β * D + (z^2 - z) / 2
        C, D = zero(complex(z)), zero(complex(z))
        h = T / n
        for _ = 1:n
            k1 = f(D)
            D1 = D + h / 2 * k1
            k2 = f(D1)
            D2 = D + h / 2 * k2
            k3 = f(D2)
            D3 = D + h * k3
            k4 = f(D3)
            C += κ * θ * h / 6 * (D + 2 * D1 + 2 * D2 + D3)
            D += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        end
        return C + σ₀^2 * D
    end
    # (σ, σ₀, λ, κ, ρ, θ): the second one has κ + λ < ρσ, the third one κ + λ < 0
    @testset "Riccati equations, parameters $params" for params in ((0.5751, sqrt(0.0175), 0.0, 1.5768, -0.5711, 0.0398), (1.5, 0.3, 0.0, 0.5, 0.9, 0.04), (0.3, 0.2, -1.5, 1.0, -0.5, 0.04))
        model = HestonProcess(params...)
        for T in (0.1, 1.0, 5.0), z in (2.0im, -7.0im, 0.5 + 40.0im, 0.5 - 3.0im, 1.0 + 2.0im, 1.0 + 60.0im)
            @test abs(exp(FinancialFFT.characteristic_exponent_i(z, model, T)) - exp(riccati_exponent(z, params..., T))) < 1e-9
        end
    end
    model = HestonProcess(0.5751, sqrt(0.0175), 0.0, 1.5768, -0.5711, 0.0398)
    @testset "Real arguments" begin
        # γ is imaginary for the largest ones
        for z in (-3.0, -1.0, 0.5, 1.5, 3.0, 6.0)
            @test FinancialFFT.characteristic_exponent_i(z, model, 1.0) ≈ real(riccati_exponent(complex(z), 0.5751, sqrt(0.0175), 0.0, 1.5768, -0.5711, 0.0398, 1.0)) rtol = 1e-8
        end
        @test iszero(FinancialFFT.characteristic_exponent_i(1, model, 1.0))
        # γ = 0 in 1 when κ + λ = ρσ
        @test iszero(FinancialFFT.characteristic_exponent_i(1, HestonProcess(0.6, 0.2, 0.0, 0.3, 0.5, 0.04), 1.0))
    end
    @testset "Vectorized function matches the scalar one" begin
        zs = collect(0.5 .+ range(0.0, 50.0, length = 11) .* im)
        @test FinancialFFT.characteristic_exponent_vi(zs, model, 1.3) ≈ [FinancialFFT.characteristic_exponent_i(z, model, 1.3) for z in zs]
    end
    # Reference value of the COS paper, Fang & Oosterlee (2008)
    @testset "Benchmark, $method_name" for (method_name, method) in (("LewisMethod", LewisMethod(600.0, 20000)), ("CosMethod", CosMethod(2^12)), ("CarrMadanLewisMethod", CarrMadanLewisMethod(600.0, 16)))
        @test abs(pricer(model, Underlying(100.0, 0.0), ZeroRate(0.0), method, EuropeanOption(1.0, 100.0)) - 5.7851554) < 1e-6
    end
end

# A truncation range on the wrong side of the heavy tail cuts real probability mass, which symmetric models do not show.
@testset "CosMethod on skewed models vs LewisMethod" begin
    S0, r, d = 100.0, 0.02, 0.01
    und = Underlying(S0, d)
    models = ("VarianceGamma" => VarianceGammaProcess(0.12, -0.3, 0.5), "Kou" => KouProcess(0.2, 5.0, 0.1, 50.0, 3.0), "Heston" => HestonProcess(1.0, 0.2, 0.0, 1.5, -0.9, 0.04))
    @testset "$model_name, T = $T" for (model_name, model) in models, T in (1.0, 5.0)
        for K in (80.0, 100.0, 120.0)
            opt = EuropeanOption(T, K)
            @test abs(pricer(model, Underlying(100.0, 0.0), ZeroRate(r), CosMethod(2^12), opt) - pricer(model, Underlying(100.0, 0.0), ZeroRate(r), LewisMethod(600.0, 20000), opt)) < 1e-4
        end
    end
end

# The share measure has much more mass in the right tail than the truncation range covers when λ₊ is close to 1: a call
# priced directly loses it (0.22 against 99.99 at λ₊ = 1.1), parity does not need it.
@testset "CosMethod on a heavy right tail vs LewisMethod" begin
    S0, T = 100.0, 1.0
    reference_method = LewisMethod(2000.0, 200000)
    @testset "λ₊ = $λ₊, K = $K" for λ₊ in (3.0, 1.5, 1.1), K in (100.0, 150.0)
        model = KouProcess(0.2, 5.0, 0.3, λ₊, 20.0)
        @testset "$opt" for opt in (EuropeanOption(T, K), EuropeanOption(T, K, false), BinaryEuropeanOption(T, K))
            @test abs(pricer(model, Underlying(S0, 0.0), ZeroRate(0.0), CosMethod(2^12), opt) - pricer(model, Underlying(S0, 0.0), ZeroRate(0.0), reference_method, opt)) < 1e-7
        end
    end
end

# The undamped transform of the time value has a kink at the forward, and decays like 1 / v²: it misses this strike by S0 / (π A).
@testset "CarrMadanMethod damping" begin
    S0, r, d, T = 100.0, 0.02, 0.01, 1.0
    und = Underlying(S0, d)
    reference_method = LewisMethod(600.0, 20000)
    opt = EuropeanOption(T, S0 * exp((r - d) * T))
    @testset "At the forward, $model_name" for (model_name, model) in model_cases()
        @test abs(pricer(model, Underlying(S0, 0.0), ZeroRate(r), CarrMadanMethod(100.0, 14), opt) - pricer(model, Underlying(S0, 0.0), ZeroRate(r), reference_method, opt)) < 1e-9
    end
    @testset "Damping below the moment bound" begin
        # the default damping would need E[S^1.75], which is not finite
        kou = KouProcess(0.2, 1.0, 0.1, 1.1, 20.0)
        price(model, maturity, damping...) = pricer(model, und, ZeroRate(r), CarrMadanMethod(100.0, 14, damping...), EuropeanOption(maturity, S0))
        # half of the distance from the bound, 0.05, and a smaller one is kept
        @test price(kou, T) ≈ price(kou, T, 0.05) rtol = 1e-12
        @test price(kou, T, 0.5) ≈ price(kou, T, 0.05) rtol = 1e-12
        @test abs(price(kou, T, 0.01) - price(kou, T, 0.05)) > 1e-12
        @test abs(pricer(kou, und, ZeroRate(r), CarrMadanMethod(100.0, 14), opt) - pricer(kou, und, ZeroRate(r), reference_method, opt)) < 1e-9
        heston = HestonProcess(1.5, 0.3, 0.0, 0.5, 0.9, 0.04)
        # the moments of Heston explode sooner at a longer maturity: a damping of 0.5 is kept at six months, and is beyond the bound at two years, as the default one
        @test abs(price(heston, 0.5) - price(heston, 0.5, 0.5)) > 1e-12
        @test price(heston, 2.0) ≈ price(heston, 2.0, 0.5) rtol = 1e-12
    end
    @testset "User defined damping" begin
        model = last(first(model_cases()))
        @test abs(pricer(model, Underlying(S0, 0.0), ZeroRate(r), CarrMadanMethod(100.0, 14, 0.5), opt) - pricer(model, Underlying(S0, 0.0), ZeroRate(r), reference_method, opt)) < 1e-9
    end
end

# Sensitivities with respect to the rate and to the model parameters, against LewisMethod.
@testset "Other models sensitivities vs LewisMethod" begin
    S0, d, T, K = 100.0, 0.01, 1.0, 100.0
    und = Underlying(S0, d)
    reference_method = LewisMethod(600.0, 20000)
    opt = EuropeanOption(T, K)
    @testset "HyperDualNumbers rate, VarianceGamma $method_name" for (method_name, method, toll) in (("CosMethod", CosMethod(2^12), 1e-5), ("CarrMadanLewisMethod", CarrMadanLewisMethod(600.0, 13), 1e-7))
        model = VarianceGammaProcess(0.2, 0.03, 0.01)
        zero_rate = ZeroRate(Hyper(0.02, 1.0, 1.0, 0.0))
        test_within(() -> max_abs_diff(pricer(model, und, zero_rate, method, opt), pricer(model, und, zero_rate, reference_method, opt)), toll)
    end
    kou_price(method) = (σ, λ, p, λ₊, λ₋) -> pricer(KouProcess(σ, λ, p, λ₊, λ₋), und, ZeroRate(0.02), method, opt)
    kou_params = [0.2, 5.0, 0.3, 30.0, 20.0]
    reference = Zygote.gradient(kou_price(reference_method), kou_params...)
    @testset "Zygote Kou parameters, $method_name" for (method_name, method, toll) in (("CosMethod", CosMethod(2^12), 1e-5), ("CarrMadanLewisMethod", CarrMadanLewisMethod(600.0, 13), 1e-8), ("CarrMadanMethod", CarrMadanMethod(600.0, 13), 1e-8))
        test_within(() -> max_abs_diff(collect(Zygote.gradient(kou_price(method), kou_params...)), collect(reference)), toll)
    end
    @testset "ForwardDiff Kou parameters, $method_name" for (method_name, method, toll) in (("LewisMethod", reference_method, 1e-8), ("CosMethod", CosMethod(2^12), 1e-5), ("CarrMadanLewisMethod", CarrMadanLewisMethod(600.0, 13), 1e-8), ("FFTDensityInverter", FFTDensityInverter(), 1e-5))
        test_within(() -> max_abs_diff(ForwardDiff.gradient(x -> kou_price(method)(x...), kou_params), collect(reference)), toll)
    end
    @testset "Mooncake Kou parameters, $method_name" for (method_name, method, toll) in (("LewisMethod", reference_method, 1e-8), ("CosMethod", CosMethod(2^12), 1e-5), ("CarrMadanLewisMethod", CarrMadanLewisMethod(600.0, 13), 1e-8), ("FFTDensityInverter", FFTDensityInverter(), 1e-5))
        test_within(() -> max_abs_diff(mooncake_gradient(x -> kou_price(method)(x...), kou_params), collect(reference)), toll)
    end
    @testset "ReverseDiff Kou parameters, $method_name" for (method_name, method, toll) in (("LewisMethod", reference_method, 1e-8), ("CosMethod", CosMethod(2^12), 1e-5), ("CarrMadanLewisMethod", CarrMadanLewisMethod(600.0, 13), 1e-8), ("FFTDensityInverter", FFTDensityInverter(), 1e-5))
        test_within(() -> max_abs_diff(ReverseDiff.gradient(x -> kou_price(method)(x...), kou_params), collect(reference)), toll)
    end
    # a recorded tape replayed at new inputs recomputes the fft in its forward pass
    @testset "ReverseDiff replayed tape, FFTDensityInverter" begin
        f = x -> kou_price(FFTDensityInverter(12))(x...)
        tape = ReverseDiff.GradientTape(f, kou_params)
        new_params = kou_params .* 1.1
        @test ReverseDiff.gradient!(tape, new_params) ≈ ReverseDiff.gradient(f, new_params)
    end
    heston_price(method) = x -> pricer(HestonProcess(x[1], x[2], x[3], x[4], x[5], x[6]), und, ZeroRate(0.02), method, opt)
    heston_params = [0.3, 0.2, 0.0, 1.5, -0.7, 0.04]
    heston_reference = ForwardDiff.gradient(heston_price(reference_method), heston_params)
    @testset "Zygote Heston parameters, CosMethod" begin
        test_within(() -> max_abs_diff(Zygote.gradient(heston_price(CosMethod(2^12)), heston_params)[1], heston_reference), 1e-5)
    end
    @testset "Heston parameters, $method_name" for (method_name, method, toll) in (("CosMethod", CosMethod(2^12), 1e-5), ("CarrMadanLewisMethod", CarrMadanLewisMethod(600.0, 13), 1e-8), ("FFTDensityInverter", FFTDensityInverter(), 1e-5))
        f = heston_price(method)
        @testset "ForwardDiff" begin
            test_within(() -> max_abs_diff(ForwardDiff.gradient(f, heston_params), heston_reference), toll)
        end
        @testset "Mooncake" begin
            test_within(() -> max_abs_diff(mooncake_gradient(f, heston_params), heston_reference), toll)
        end
        @testset "ReverseDiff" begin
            test_within(() -> max_abs_diff(ReverseDiff.gradient(f, heston_params), heston_reference), toll)
        end
    end
end
