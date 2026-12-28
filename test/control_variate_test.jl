# ControlVariate (#99): the prices of the method without it, within the tolerance, on fewer nodes.
using Random: Xoshiro

# A model of a user that declares no moment bound: the exponent of another one.
struct UndeclaredProcess{M <: FinancialMonteCarlo.BaseProcess} <: FinancialMonteCarlo.BaseProcess
    model::M
end
FinancialFFT.characteristic_exponent_i(imv, process::UndeclaredProcess, T) = FinancialFFT.characteristic_exponent_i(imv, process.model, T)
FinancialFFT.characteristic_exponent_vi(imv, process::UndeclaredProcess, T) = FinancialFFT.characteristic_exponent_vi(imv, process.model, T)

@testset "ControlVariate" begin
    und, zero_rate = Underlying(100.0, 0.01), ZeroRate(0.02)
    Ks, iscall = [60.0, 85.0, 100.0, 120.0, 160.0], [false, true, true, false, true]
    smiles(T) = (FinancialMonteCarlo.EuropeanOptionSmile(T, Ks, iscall), FinancialMonteCarlo.BinaryEuropeanOptionSmile(T, Ks, iscall))
    options(T) = (EuropeanOption(T, 110.0), EuropeanOption(T, 90.0, false), BinaryEuropeanOption(T, 110.0), BinaryEuropeanOption(T, 90.0, false))
    exact(model, payoff) = pricer(model, und, zero_rate, LewisMethod(3000.0, 60001), payoff)
    max_error(model, method, payoff) = maximum(abs.(pricer(model, und, zero_rate, method, payoff) .- exact(model, payoff)))
    # the models of the tests, and two whose moments end early: an upper bound of 5 (Kou) and a lower one of 1.4 (Variance Gamma)
    models = ["BlackScholes" => BlackScholesProcess(0.2), model_cases()..., "heavy Kou" => KouProcess(0.15, 0.5, 0.1, 5.0, 3.0), "heavy Variance Gamma" => VarianceGammaProcess(0.25, -0.5, 1.2)]

    @testset "tolerance, $(nameof(typeof(method(1e-4)))), $name" for method in (LewisMethod, CarrMadanMethod), (name, model) in models
        for ε in (1e-2, 1e-4, 1e-6), payoff in (smiles(1.5)..., options(1.5)...)
            @test max_error(model, ControlVariate(method(ε)), payoff) < ε
        end
    end
    # a law much narrower than the strikes: the copies of the difference could be closer than the far strikes, which the strike grid of Carr-Madan has to hold
    @testset "short maturity, $(nameof(typeof(method(1e-4)))), $name" for method in (LewisMethod, CarrMadanMethod), (name, model) in ("Merton" => MertonProcess(0.07, 0.3, -0.07, 0.02), "Kou" => KouProcess(0.1, 0.5, 0.4, 30.0, 25.0), "Heston" => HestonProcess(0.3, 0.1, 0.0, 1.5, -0.7, 0.01))
        for ε in (1e-2, 1e-5), payoff in smiles(0.05)
            @test max_error(model, ControlVariate(method(ε)), payoff) < ε
        end
    end
    @testset "without a declared moment bound, $name" for (name, model) in models
        for payoff in smiles(1.5)
            @test max_error(UndeclaredProcess(model), ControlVariate(LewisMethod(1e-6)), payoff) < 1e-6
        end
    end
    # A step so large that the method alone is off by several units: the copies of the price that it adds cancel with those of the reference.
    @testset "few nodes, $(nameof(typeof(method)))" for method in (LewisMethod(60.0, 61), CarrMadanMethod(80.0, 5))
        heston = last(last(model_cases()))
        for payoff in smiles(1.5)
            @test max_error(heston, ControlVariate(method), payoff) < 1e-3 * max_error(heston, method, payoff)
        end
    end
    # nothing in the wrapper depends on the method
    @testset "every method, $(nameof(typeof(method)))" for (method, tolerance) in (CosMethod(1e-6) => 2e-6, CosMethod(512) => 1e-9, CarrMadanLewisMethod(1e-4) => 2e-4, CosDensityMethod() => 1e-6, FFTDensityInverter() => 1e-6)
        kou = last(model_cases()[2])
        for payoff in (smiles(1.5)..., options(1.5)...)
            @test max_error(kou, ControlVariate(method), payoff) < tolerance
        end
    end
    @testset "reference" begin
        heston = last(last(model_cases()))
        for σ in (0.1, 0.4), payoff in smiles(1.5)
            @test max_error(heston, ControlVariate(LewisMethod(1e-6); reference = BlackScholesProcess(σ)), payoff) < 1e-6
        end
        # a model without a closed form cannot be one
        @test_throws MethodError pricer(heston, und, zero_rate, ControlVariate(LewisMethod(1e-6); reference = heston), EuropeanOption(1.0, 100.0))
        # curves, whose integrals the closed form takes as average rates
        rates, dividends = ZeroRate(FinancialMonteCarlo.RateCurve([0.01, 0.03], 2.0)), Underlying(100.0, FinancialMonteCarlo.RateCurve([0.0, 0.02], 2.0))
        for payoff in smiles(1.5)
            @test maximum(abs.(pricer(heston, dividends, rates, ControlVariate(LewisMethod(1e-6)), payoff) .- pricer(heston, dividends, rates, LewisMethod(1000.0, 20001), payoff))) < 1e-6
        end
    end
    @testset "random models" begin
        rng = Xoshiro(99)
        between(a, b) = a * (b / a)^rand(rng)
        makers = (() -> KouProcess(between(0.1, 0.5), between(0.1, 10.0), rand(rng), between(3.0, 50.0), between(1.0, 50.0)), () -> HestonProcess(between(0.1, 2.0), between(0.1, 0.5), 0.0, between(0.5, 5.0), 1.8 * rand(rng) - 0.9, between(0.01, 0.2)), () -> NormalInverseGaussianProcess(between(0.1, 0.5), 0.4 * rand(rng) - 0.2, between(0.01, 0.3)))
        for maker in makers, method in (LewisMethod, CarrMadanMethod), _ = 1:20
            model, T, ε = maker(), between(0.2, 3.0), between(1e-6, 1e-2)
            for payoff in smiles(T)
                @test max_error(model, ControlVariate(method(ε)), payoff) < ε
            end
        end
    end
    # the choice of the size reads the values of the model only
    @testset "hyper-dual numbers in the model, $(nameof(typeof(method)))" for method in (LewisMethod(1e-6), CarrMadanMethod(1e-6))
        price(σ) = pricer(MertonProcess(σ, 0.3, -0.07, 0.2), und, zero_rate, ControlVariate(method), EuropeanOption(1.0, 110.0))
        hyper = price(Hyper(0.3, 1.0, 1.0, 0.0))
        @test hyper.epsilon1 ≈ ForwardDiff.derivative(price, 0.3) rtol = 1e-8
        @test hyper.epsilon12 ≈ ForwardDiff.derivative(σ -> ForwardDiff.derivative(price, σ), 0.3) rtol = 1e-8
    end
    @testset "float types and mode" begin
        merton = MertonProcess(0.2f0, 5.0f0, 0.03f0, 0.02f0)
        for method in (LewisMethod(1.0f-2), CarrMadanMethod(1.0f-1), LewisMethod(30.0f0, 61))
            price = @inferred pricer(merton, Underlying(100.0f0, 0.01f0), ZeroRate(0.02f0), ControlVariate(method), EuropeanOption(1.0f0, 105.0f0))
            @test price isa Float32
        end
        method = ControlVariate(LewisMethod(1e-4))
        threaded = FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.MultiThreading())
        @test FinancialMonteCarlo.execution_mode(method) isa FinancialMonteCarlo.SerialMode && FinancialMonteCarlo.execution_mode(threaded) isa FinancialMonteCarlo.MultiThreading
        for payoff in smiles(1.0)
            @test pricer(BlackScholesProcess(0.2), und, zero_rate, threaded, payoff) ≈ pricer(BlackScholesProcess(0.2), und, zero_rate, method, payoff)
        end
    end
end
