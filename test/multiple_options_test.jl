# Pricing several options at once must give the same prices as pricing them one by one.
@testset "Multiple options" begin
    S0, r, d = 100.0, 0.02, 0.01
    und = Underlying(S0, d)
    model = MertonProcess(0.2, 5.0, 0.03, 0.02)
    zero_rate = ZeroRate(r)
    scalar_prices_of(model, method, opts) = [pricer(model, und, zero_rate, method, opt) for opt in opts]
    scalar_prices(method, opts) = scalar_prices_of(model, method, opts)

    @testset "Options with different maturities, $name" for (name, method) in ("LewisMethod" => LewisMethod(600.0, 20000), "CosMethod" => CosMethod(2^12), "CarrMadanLewisMethod" => CarrMadanLewisMethod(600.0, 16), "CarrMadanMethod" => CarrMadanMethod(400.0, 18), "FFTDensityInverter" => FFTDensityInverter(), "CosDensityMethod" => CosDensityMethod())
        opts = [EuropeanOption(1.0, 100.0), EuropeanOption(0.5, 70.0), BinaryEuropeanOption(1.0, 120.0, false), EuropeanOption(2.0, 100.0), BinaryEuropeanOption(0.5, 100.0)]
        @test max_abs_diff(pricer.(model, und, zero_rate, method, opts), scalar_prices(method, opts)) < 1e-12
    end

    Ks = [80.0, 90.0, 100.0, 110.0, 120.0]
    calls = [true, false, true, false, true]
    @testset "Smiles, $name" for (name, method) in ("LewisMethod" => LewisMethod(600.0, 20000), "CosMethod" => CosMethod(2^12), "CarrMadanLewisMethod" => CarrMadanLewisMethod(600.0, 16), "CarrMadanMethod" => CarrMadanMethod(400.0, 18), "FFTDensityInverter" => FFTDensityInverter(), "CosDensityMethod" => CosDensityMethod())
        smile = FinancialMonteCarlo.EuropeanOptionSmile(1.0, Ks, calls)
        @test max_abs_diff(pricer(model, und, zero_rate, method, smile), scalar_prices(method, EuropeanOption.(1.0, Ks, calls))) < 1e-12
        binary_smile = FinancialMonteCarlo.BinaryEuropeanOptionSmile(1.0, Ks, calls)
        @test max_abs_diff(pricer(model, und, zero_rate, method, binary_smile), scalar_prices(method, BinaryEuropeanOption.(1.0, Ks, calls))) < 1e-12
    end

    # Outside SerialMode the smiles of LewisMethod and CosMethod are one broadcast over terms and strikes (the path of the
    # GPU, #46) instead of the Clenshaw recurrence: MultiThreading takes it on the CPU.
    @testset "Smiles outside SerialMode, $name, N = $N" for (name, method_N) in ("LewisMethod" => N -> LewisMethod(600.0, N), "CosMethod" => N -> CosMethod(N)), N in (4096, 4097)
        method = method_N(N)
        for smile in (FinancialMonteCarlo.EuropeanOptionSmile(1.0, Ks, calls), FinancialMonteCarlo.BinaryEuropeanOptionSmile(1.0, Ks, calls))
            @test max_abs_diff(pricer(model, und, zero_rate, FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.MultiThreading()), smile), pricer(model, und, zero_rate, method, smile)) < 1e-12
        end
    end

    # A payoff without a formula must not fall back on the vanilla one.
    @test_throws MethodError pricer(model, und, zero_rate, CarrMadanLewisMethod(600.0, 16), BarrierOptionUpOut(1.0, 100.0, 120.0))

    # Several strikes on one density, against the sum of the scalar prices.
    @testset "Smile gradients, FFTDensityInverter, $kind" for (kind, smile_type, option_type) in (("european", FinancialMonteCarlo.EuropeanOptionSmile, EuropeanOption), ("binary", FinancialMonteCarlo.BinaryEuropeanOptionSmile, BinaryEuropeanOption))
        method = FFTDensityInverter()
        build(x) = MertonProcess(x[1], 5.0, 0.03, 0.02)
        smile_sum(x) = sum(pricer(build(x), Underlying(x[2], d), zero_rate, method, smile_type(1.0, x[3] .* Ks, calls)))
        scalar_sum(x) = sum(pricer(build(x), Underlying(x[2], d), zero_rate, method, option_type(1.0, x[3] * K, iscall)) for (K, iscall) in zip(Ks, calls))
        x = [0.2, S0, 1.0]
        reference = ForwardDiff.gradient(scalar_sum, x)
        @test max_abs_diff(ForwardDiff.gradient(smile_sum, x), reference) < 1e-11
        @test max_abs_diff(ReverseDiff.gradient(smile_sum, x), reference) < 1e-11
        @test max_abs_diff(Zygote.gradient(smile_sum, x)[1], reference) < 1e-11
        @test max_abs_diff(mooncake_gradient(smile_sum, x), reference) < 1e-11
    end

    # The strikes of a smile share the density, whose range does not depend on them.
    @testset "Smile of FFTDensityInverter in Black Scholes" begin
        sigma = 0.2
        bs = BlackScholesProcess(sigma)
        prices = pricer(bs, und, zero_rate, FFTDensityInverter(), FinancialMonteCarlo.EuropeanOptionSmile(1.0, Ks, calls))
        @test max_abs_diff(prices, blsprice.(S0, Ks, r, 1.0, sigma, d, calls)) < 1e-8
    end

    # The truncation range shrinks with the maturity and, for Kou, is limited by the exponential moment bound.
    @testset "Short maturities, CosMethod, $model_name" for (model_name, short_model) in model_cases()
        for T in (0.05, 0.25, 0.5)
            opt = EuropeanOption(T, 100.0)
            @test abs(pricer(short_model, und, zero_rate, CosMethod(2^12), opt) - pricer(short_model, und, zero_rate, LewisMethod(600.0, 20000), opt)) < 1e-5
        end
    end
    # The truncation range covers the forward of every strike, however far it is from S0: at short maturities these
    # strikes are many half widths away from it.
    @testset "Strike far from the spot, CosMethod" begin
        @testset "K = $K, isCall = $isCall" for K in (50.0, 80.0, 120.0, 300.0), isCall in (true, false)
            opt = EuropeanOption(0.01, K, isCall)
            @test abs(pricer(model, und, zero_rate, CosMethod(2^12), opt) - pricer(model, und, zero_rate, LewisMethod(600.0, 20000), opt)) < 1e-5
        end
        # strikes on both sides of the range
        Ks = [50.0, 80.0, 100.0, 120.0, 300.0]
        isCall = [true, false, true, false, true]
        for (smile, payoff) in ((FinancialMonteCarlo.EuropeanOptionSmile(0.01, Ks, isCall), EuropeanOption), (FinancialMonteCarlo.BinaryEuropeanOptionSmile(0.01, Ks, isCall), BinaryEuropeanOption))
            @test maximum(abs.(pricer(model, und, zero_rate, CosMethod(2^12), smile) .- pricer.(model, und, zero_rate, CosMethod(2^12), payoff.(0.01, Ks, isCall)))) < 1e-10
        end
    end
    # Every strike of a COS smile has the range of the option priced alone (#155): the same prices with few terms too, where
    # the series has not converged and a range shared by the strikes gave other ones; also for strikes outside the range.
    @testset "One range per strike, CosMethod, $model_name" for (model_name, smile_model) in vcat(["Black Scholes" => BlackScholesProcess(0.2)], model_cases())
        T = 0.1
        far_Ks = [20.0, 70.0, 85.0, 100.0, 115.0, 130.0, 2000.0]
        isCall = [true, false, true, false, true, false, true]
        for (smile_type, option_type) in ((FinancialMonteCarlo.EuropeanOptionSmile, EuropeanOption), (FinancialMonteCarlo.BinaryEuropeanOptionSmile, BinaryEuropeanOption))
            smile, options = smile_type(T, far_Ks, isCall), option_type.(T, far_Ks, isCall)
            for method in (CosMethod(16), CosMethod(64; tail = 1e-6))
                @test max_abs_diff(pricer(smile_model, und, zero_rate, method, smile), scalar_prices_of(smile_model, method, options)) < 1e-11
                @test max_abs_diff(pricer(smile_model, und, zero_rate, FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.MultiThreading()), smile), pricer(smile_model, und, zero_rate, method, smile)) < 1e-11
            end
            # the tolerance asks for the terms of the option at the largest strike; the lower end of the range of a binary is halfway to the smallest one
            # (#174), so a smile of binaries has the lower tail of its first option and the upper tail of its last one
            fixed(opt) = FinancialFFT.cos_fixed_method(CosMethod(1e-6), smile_model, und, zero_rate, opt).grid
            if smile_type === FinancialMonteCarlo.EuropeanOptionSmile
                @test fixed(smile) == fixed(last(options))
            else
                @test fixed(smile).tail == (fixed(first(options)).tail[1], fixed(last(options)).tail[2])
                @test fixed(smile).N >= fixed(last(options)).N
            end
        end
        # below the range the put is zero, above it the call
        puts = pricer(smile_model, und, zero_rate, CosMethod(1e-6), FinancialMonteCarlo.EuropeanOptionSmile(T, [1.0, 20.0], [false, false]))
        @test maximum(abs.(puts)) < 1e-12
        @test abs(pricer(smile_model, und, zero_rate, CosMethod(1e-6), EuropeanOption(T, 2000.0))) < 1e-6
    end
    # The derivatives of the computed prices on every back-end, with few terms, inside and outside the range (#155).
    @testset "Smile gradients, CosMethod, $kind" for (kind, smile_type, option_type) in (("european", FinancialMonteCarlo.EuropeanOptionSmile, EuropeanOption), ("binary", FinancialMonteCarlo.BinaryEuropeanOptionSmile, BinaryEuropeanOption))
        method = CosMethod(24)
        far_Ks = [20.0, 80.0, 90.0, 100.0, 110.0, 120.0, 2000.0]
        isCall = [true, false, true, false, true, false, true]
        build(x) = HestonProcess(x[1], x[4], 0.0, 1.5, -0.7, 0.04)
        smile_sum(x) = sum(pricer(build(x), Underlying(x[2], d), zero_rate, method, smile_type(0.1, x[3] .* far_Ks, isCall)) ./ far_Ks)
        x = [0.3, S0, 1.0, 0.2]
        reference = map(eachindex(x)) do k
            h = 1e-5 * x[k]
            e = [i == k ? h : 0.0 for i in eachindex(x)]
            (smile_sum(x + e) - smile_sum(x - e)) / 2h
        end
        tolerance = 1e-7 * maximum(abs.(reference))
        @test max_abs_diff(ForwardDiff.gradient(smile_sum, x), reference) < tolerance
        @test max_abs_diff(ReverseDiff.gradient(smile_sum, x), reference) < tolerance
        @test max_abs_diff(Zygote.gradient(smile_sum, x)[1], reference) < tolerance
        @test max_abs_diff(mooncake_gradient(smile_sum, x), reference) < tolerance
        # the same outside SerialMode (the path of the GPU, on arrays of the host), a smile and one option
        threads = FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.MultiThreading())
        threads_sum(x) = sum(pricer(build(x), Underlying(x[2], d), zero_rate, threads, smile_type(0.1, x[3] .* far_Ks, isCall)) ./ far_Ks)
        one_price(m) = x -> pricer(build(x), Underlying(x[2], d), zero_rate, m, option_type(0.1, 105 * x[3], true))
        for (f, exact) in ((threads_sum, ForwardDiff.gradient(smile_sum, x)), (one_price(threads), ForwardDiff.gradient(one_price(method), x)))
            toll = 1e-8 * maximum(abs.(exact))
            @test max_abs_diff(ForwardDiff.gradient(f, x), exact) < toll
            @test max_abs_diff(Zygote.gradient(f, x)[1], exact) < toll
            @test max_abs_diff(mooncake_gradient(f, x), exact) < toll
        end
        # the spot alone: the coefficients of the series are plain numbers, only the points carry derivatives
        delta(price) = ForwardDiff.derivative(price, S0)
        smile_delta = delta(s -> pricer(build(x), Underlying(s, d), zero_rate, method, smile_type(0.1, far_Ks, isCall)))
        @test max_abs_diff(smile_delta, [delta(s -> pricer(build(x), Underlying(s, d), zero_rate, method, option_type(0.1, K, c))) for (K, c) in zip(far_Ks, isCall)]) < 1e-12
    end
    # The path of the GPU for the Lewis smiles, on arrays of the host: its reverse rule against the sum of SerialMode.
    @testset "Smile gradients outside SerialMode, LewisMethod, $(nameof(smile_type))" for smile_type in (FinancialMonteCarlo.EuropeanOptionSmile, FinancialMonteCarlo.BinaryEuropeanOptionSmile)
        method = LewisMethod(200.0, 801)
        Ks_smile, isCall_smile = [60.0, 90.0, 100.0, 120.0], [true, false, true, false]
        x = [0.3, S0, 1.0, 0.2]
        smile_sum(m) = x -> sum(pricer(HestonProcess(x[1], x[4], 0.0, 1.5, -0.7, 0.04), Underlying(x[2], d), zero_rate, m, smile_type(0.5, x[3] .* Ks_smile, isCall_smile)) ./ Ks_smile)
        exact = ForwardDiff.gradient(smile_sum(method), x)
        threads_sum = smile_sum(FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.MultiThreading()))
        for gradient in (ForwardDiff.gradient(threads_sum, x), Zygote.gradient(threads_sum, x)[1], mooncake_gradient(threads_sum, x))
            @test max_abs_diff(gradient, exact) < 1e-10 * maximum(abs.(exact))
        end
    end
    # The mode is part of the method (FinancialMonteCarlo 0.6): with_mode rebuilds it; the five-argument forms with a
    # trailing mode were removed in 0.7 (#93).
    @testset "Mode of the method, $(case.name)" for case in METHOD_CASES
        method = case.method
        @test FinancialMonteCarlo.execution_mode(method) == FinancialMonteCarlo.SerialMode()
        @test FinancialMonteCarlo.execution_mode(FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.MultiThreading(2))) == FinancialMonteCarlo.MultiThreading(2)
        @test_throws MethodError pricer(model, und, zero_rate, method, EuropeanOption(1.0, 105.0), FinancialMonteCarlo.SerialMode())
        method isa Union{CosDensityMethod, FFTDensityInverter} && @test_throws MethodError density(model, und, zero_rate, method, 1.0, FinancialMonteCarlo.SerialMode())
    end
end
