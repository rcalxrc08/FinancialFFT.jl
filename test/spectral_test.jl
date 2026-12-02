# The Dual Spectral Theorem (#49, docs/src/spectral.md): LewisMethod with a Taylor1 parameter gives every order, and the
# polynomial multipliers of d, r and S0 relate the Greeks of a call to the prices of a call, a digital and an
# asset-or-nothing option, in every Lévy model.
@testset "Dual Spectral Theorem" begin
    method = LewisMethod(600.0, 20001)
    S0, d, r, T, K = 100.0, 0.01, 0.02, 1.1, 105.0
    derivatives(f, x, n) = (p = f(x + Taylor1(n)); [factorial(k) * getcoeff(p, k) for k = 0:n])
    call_price(model; s = S0, q = d, ρ = r) = pricer(model, Underlying(s, q), ZeroRate(ρ), method, EuropeanOption(T, K))
    @testset "Taylor1 against nested ForwardDiff, Merton λ" begin
        price(λ) = call_price(MertonProcess(0.2, λ, 0.03, 0.02))
        taylor = derivatives(price, 5.0, 3)
        @test taylor[1] ≈ price(5.0) rtol = 1e-14
        @test taylor[2] ≈ ForwardDiff.derivative(price, 5.0) rtol = 1e-12
        @test taylor[3] ≈ ForwardDiff.derivative(λ -> ForwardDiff.derivative(price, λ), 5.0) rtol = 1e-12
    end
    @testset "identities of d, r and S0, $name" for (name, model) in ("Black–Scholes" => BlackScholesProcess(0.2), "Merton" => MertonProcess(0.2, 5.0, 0.03, 0.02), "Variance Gamma" => VarianceGammaProcess(0.2, -0.1, 0.2))
        C = call_price(model)
        B = pricer(model, Underlying(S0, d), ZeroRate(r), method, BinaryEuropeanOption(T, K))
        A = C + K * B   # asset-or-nothing: the price of Φ'
        Γ = derivatives(s -> call_price(model; s = s), S0, 2)[3]
        gd = derivatives(q -> call_price(model; q = q), d, 2)
        gr = derivatives(ρ -> call_price(model; ρ = ρ), r, 2)
        @test gd[2] ≈ -T * A rtol = 1e-12
        @test gr[2] ≈ T * K * B rtol = 1e-12
        @test gd[3] ≈ T^2 * (A + S0^2 * Γ) rtol = 1e-12
        @test gr[3] ≈ T^2 * (S0^2 * Γ - K * B) rtol = 1e-12
    end
end
