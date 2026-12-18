# CarrMadanMethod(ε) and CarrMadanLewisMethod(ε): A and Npow chosen at pricing time from a price tolerance (issue #41);
# LewisMethod(ε): A and N; CosMethod(ε): the number of terms (#48).
@testset "FFT parameters from a tolerance" begin
    S0, r, d = 100.0, 0.02, 0.01
    und = Underlying(S0, d)
    zero_rate = ZeroRate(r)
    Ks = collect(range(50.0, 200.0, length = 31))
    iscall = [isodd(i) for i in eachindex(Ks)]
    constructors = ("CarrMadanMethod" => CarrMadanMethod, "CarrMadanLewisMethod" => CarrMadanLewisMethod, "LewisMethod" => LewisMethod, "CosMethod" => CosMethod)
    # a node budget too small for ε = 1e-10
    too_few_nodes = Dict("CarrMadanMethod" => (Npow_max = 8,), "CarrMadanLewisMethod" => (Npow_max = 8,), "LewisMethod" => (N_max = 101,), "CosMethod" => (N_max = 10,))
    smiles(T) = (:vanilla => FinancialMonteCarlo.EuropeanOptionSmile(T, Ks, iscall), :binary => FinancialMonteCarlo.BinaryEuropeanOptionSmile(T, Ks, iscall))
    # the method with the grid that the tolerance gives for this model and payoff
    resolved(method::CarrMadanMethod, model, zr, opt; und) = CarrMadanMethod(FinancialFFT.fft_grid(method.grid, method, model, und, zr, opt)..., method.α)
    resolved(method::CarrMadanLewisMethod, model, zr, opt; und) = CarrMadanLewisMethod(FinancialFFT.fft_grid(method.grid, method, model, und, zr, opt)...)
    resolved(method::LewisMethod, model, zr, opt; und) = LewisMethod(FinancialFFT.quadrature_grid(method.grid, method, model, und, zr, opt)...)
    # the number of terms; the range is the one of the fixed form unless ε is below its tail probability
    resolved(method::CosMethod, model, zr, opt; und) = CosMethod(last(FinancialFFT.cos_range_and_terms(method.grid, model, und, zr, opt)))
    # the float type of the grid, where the method has one (COS has only a number of terms)
    grid_float_type(method) = hasproperty(method.grid, :A) ? typeof(method.grid.A) : nothing
    @testset "Black Scholes, $name, $payoff, T = $T, ε = $ε" for (name, ctor) in constructors, T in (0.1, 2.0), ε in (1e-5, 1e-9), (payoff, opt) in smiles(T)
        sigma = 0.2
        model = BlackScholesProcess(sigma)
        exact = payoff == :vanilla ? blsprice.(S0, Ks, r, T, sigma, d, iscall) : blsbin.(S0, Ks, r, T, sigma, d, iscall)
        @test maximum(abs.(pricer(model, und, zero_rate, ctor(ε), opt) .- exact)) < ε
    end
    reference = LewisMethod(2000.0, 200000)
    @testset "$model_name, $name, $payoff" for (model_name, model) in model_cases(), (name, ctor) in constructors, (payoff, opt) in smiles(1.0)
        ε = 1e-7
        @test maximum(abs.(pricer(model, und, zero_rate, ctor(ε), opt) .- pricer(model, und, zero_rate, reference, opt))) < ε
    end
    @testset "a single option, $name" for (name, ctor) in constructors
        model = BlackScholesProcess(0.2)
        opt = EuropeanOption(1.0, 120.0)
        @test abs(pricer(model, und, zero_rate, ctor(1e-9), opt) - blsprice(S0, 120.0, r, 1.0, 0.2, d)) < 1e-9
    end
    @testset "too many nodes, $name" for (name, ctor) in constructors
        model = BlackScholesProcess(0.2)
        @test_throws ArgumentError pricer(model, und, zero_rate, ctor(1e-10; too_few_nodes[name]...), EuropeanOption(1.0, 100.0))
    end
    # The parameters are constants: the gradients are those of the method with the same parameters, given, on every
    # back-end. At ε = 1e-12 the tail probability of the COS range is below its 1e-14 floor, the branch that a large
    # strike takes at 1e-10 (DAX, FinancialCalibrator#10): its dual tail reached the Chernoff bracketing.
    @testset "AD, $name, ε = $ε" for (name, ctor) in constructors, ε in (1e-9, 1e-12)
        opt = EuropeanOption(1.0, 100.0)
        x = [S0, r, 0.2]
        method = ctor(ε)
        price(method) = x -> pricer(BlackScholesProcess(x[3]), Underlying(x[1], d), ZeroRate(x[2]), method, opt)
        fixed = resolved(method, BlackScholesProcess(0.2), zero_rate, opt; und = Underlying(S0, d))
        @test grid_float_type(fixed) in (Float64, nothing)
        reference = ForwardDiff.gradient(price(fixed), x)
        @test abs(reference[3] - blsvega(S0, 100.0, r, 1.0, 0.2, d)) < 1e-7
        # below the floor the range is wider than the one of the fixed form with the same N: 6e-12 apart
        tol = name == "CosMethod" && ε < 1e-10 ? 1e-10 : 1e-12
        @test maximum(abs.(ForwardDiff.gradient(price(method), x) .- reference)) < tol
        @test maximum(abs.(ReverseDiff.gradient(price(method), x) .- reference)) < tol
        @test maximum(abs.(only(Zygote.gradient(price(method), x)) .- reference)) < tol
        # Mooncake against ForwardDiff on COS: 7.7e-12 on the delta with N = 32 terms, as for the fixed form
        @test maximum(abs.(mooncake_gradient(price(method), x) .- reference)) < (name == "CosMethod" ? 1e-10 : 1e-12)
    end
    @testset "Float32, $name, $payoff" for (name, ctor) in constructors, payoff in (:vanilla, :binary)
        model = BlackScholesProcess(0.2f0)
        zr = ZeroRate(0.02f0)
        opt = payoff == :vanilla ? FinancialMonteCarlo.EuropeanOptionSmile(1.0f0, Float32.(Ks), iscall) : FinancialMonteCarlo.BinaryEuropeanOptionSmile(1.0f0, Float32.(Ks), iscall)
        method = ctor(1e-3)
        @test grid_float_type(resolved(method, model, zr, opt; und = Underlying(100.0f0, 0.01f0))) in (Float32, nothing)
        prices = pricer(model, Underlying(100.0f0, 0.01f0), zr, method, opt)
        @test eltype(prices) == Float32
        exact = payoff == :vanilla ? blsprice.(S0, Ks, r, 1.0, 0.2, d, iscall) : blsbin.(S0, Ks, r, 1.0, 0.2, d, iscall)
        @test maximum(abs.(prices .- exact)) < 1e-3
    end
    # LewisMethod(ε) and CosMethod(ε) are not wasteful: on Black Scholes the error of Lewis is above ε / 10 (0.4-0.6 ε
    # measured, 2026-11-26), the one of COS above ε / 100 (its envelope of the payoff coefficients is looser: 0.03-0.19 ε
    # on six models, and an extra term costs little where the series converges geometrically); a given grid stays the
    # given one.
    @testset "$name(ε), error near ε, T = $T, $payoff" for (name, ctor, factor) in (("LewisMethod", LewisMethod, 10), ("CosMethod", CosMethod, 100)), T in (0.1, 2.0), (payoff, opt) in smiles(T)
        sigma, ε = 0.2, 1e-9
        exact = payoff == :vanilla ? blsprice.(S0, Ks, r, T, sigma, d, iscall) : blsbin.(S0, Ks, r, T, sigma, d, iscall)
        error = maximum(abs.(pricer(BlackScholesProcess(sigma), und, zero_rate, ctor(ε), opt) .- exact))
        @test ε / factor < error < ε
    end
    @test last(FinancialFFT.cos_range_and_terms(CosMethod(256).grid, BlackScholesProcess(0.2), und, zero_rate, EuropeanOption(1.0, 100.0))) == 256
    # CosMethod(N; tail): the default is the tail of 1e-14; a looser one narrows the range, so that fewer terms reach the
    # accuracy of the series, the truncated mass bounding the error; the derivatives are those of the computed prices
    # (the range keeps its derivatives, #64). cos_fixed_method: the fixed form that prices as CosMethod(ε) does.
    @testset "CosMethod(N; tail)" begin
        heston = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04)
        smile = FinancialMonteCarlo.EuropeanOptionSmile(1.0, Ks, iscall)
        @test CosMethod(256).grid.tail === nothing
        @test pricer(heston, und, zero_rate, CosMethod(256; tail = 1e-14), smile) == pricer(heston, und, zero_rate, CosMethod(256), smile)
        @test_throws DomainError CosMethod(256; tail = 0.0)
        @test_throws DomainError CosMethod(256; tail = 1.0)
        reference = pricer(heston, und, zero_rate, CosMethod(2^14), smile)
        @test maximum(abs.(pricer(heston, und, zero_rate, CosMethod(512; tail = 1e-8), smile) .- reference)) < 1e-8
        # 96 terms: 2e-5 with the default tail, 1e-7 with 1e-8 (2026-12-13)
        error_of(method) = maximum(abs.(pricer(heston, und, zero_rate, method, smile) .- reference))
        @test error_of(CosMethod(96; tail = 1e-8)) < error_of(CosMethod(96)) / 20
        @test (@inferred pricer(heston, und, zero_rate, CosMethod(64; tail = 1e-8), smile)) isa Vector{Float64}
        @test pricer(BlackScholesProcess(0.2f0), Underlying(100.0f0, 0.0f0), ZeroRate(0.01f0), CosMethod(128; tail = 1e-6), EuropeanOption(1.0f0, 100.0f0)) isa Float32
        x0 = [S0, r, 0.3, 0.2, 1.5, -0.7, 0.04]
        price(x) = sum(pricer(HestonProcess(x[3], x[4], 0.0, x[5], x[6], x[7]), Underlying(x[1], d), ZeroRate(x[2]), CosMethod(64; tail = 1e-8), smile))
        fd = map(eachindex(x0)) do k
            h = 1e-6 * max(abs(x0[k]), 1e-2)
            e = zeros(length(x0))
            e[k] = h
            (price(x0 + e) - price(x0 - e)) / 2h
        end
        @test maximum(abs.(ForwardDiff.gradient(price, x0) - fd)) < 1e-6 * maximum(abs.(fd))
        @test maximum(abs.(only(Zygote.gradient(price, x0)) - fd)) < 1e-6 * maximum(abs.(fd))
        # at the floor of 1e-14 and below it (a tiny ε on a wide smile)
        @testset "cos_fixed_method, ε = $ε" for (ε, opt) in ((1e-8, smile), (1e-13, FinancialMonteCarlo.EuropeanOptionSmile(0.1, [50.0, 400.0], [false, true])))
            method = CosMethod(ε)
            fixed = FinancialFFT.cos_fixed_method(method, heston, und, zero_rate, opt)
            @test fixed isa CosMethod{<:FinancialFFT.CosTerms}
            @test (fixed.grid.tail === nothing) == (ε == 1e-8)
            @test pricer(heston, und, zero_rate, fixed, opt) == pricer(heston, und, zero_rate, method, opt)
        end
        @test FinancialFFT.cos_fixed_method(CosMethod(256), heston, und, zero_rate, smile) == CosMethod(256)
    end
    @test CosMethod(1e-8) isa CosMethod{<:FinancialFFT.CosTolerance}
    @test (@inferred pricer(BlackScholesProcess(0.2), und, zero_rate, CosMethod(1e-8), last(smiles(1.0)[1]))) isa Vector{Float64}
    @test_throws DomainError CosMethod(-1e-8)
    # FinancialFFT#101: Kou with rare up jumps (the DAX optimum of a Kou calibration) has a range [-4.2, 32.2] at T = 1/6,
    # where CosMethod(512) errs by 1e-2; the tolerance asks for more than 1000 terms
    @testset "Kou with rare up jumps (#101)" begin
        model = KouProcess(0.117, 1.57, 7e-10, 1.00002, 9.12)
        opt = FinancialMonteCarlo.EuropeanOptionSmile(1 / 6, collect(70.0:5.0:130.0), collect(70.0:5.0:130.0) .>= 100.0)
        method = CosMethod(1e-9)
        @test last(FinancialFFT.cos_range_and_terms(method.grid, model, und, zero_rate, opt)) > 1000
        @test maximum(abs.(pricer(model, und, zero_rate, method, opt) .- pricer(model, und, zero_rate, LewisMethod(1e-12), opt))) < 1e-9
    end
    @test FinancialFFT.quadrature_grid(LewisMethod(600.0, 20000).grid, LewisMethod(600.0, 20000), BlackScholesProcess(0.2), und, zero_rate, EuropeanOption(1.0, 100.0)) == (600.0, 20000)
    @test LewisMethod(1e-8) isa LewisMethod{<:FinancialFFT.QuadratureTolerance}
    # Julia 1.10 (the LTS) does not infer the sizing of LewisMethod(ε) here, 1.11 and later do (#137)
    if VERSION >= v"1.11"
        @test (@inferred pricer(BlackScholesProcess(0.2), und, zero_rate, LewisMethod(1e-8), last(smiles(1.0)[1]))) isa Vector{Float64}
    else
        @test_broken (@inferred pricer(BlackScholesProcess(0.2), und, zero_rate, LewisMethod(1e-8), last(smiles(1.0)[1]))) isa Vector{Float64}
    end
    @test_throws DomainError LewisMethod(-1e-8)
    # A low-variance Heston (4% volatility, T = 1/6): its exponent decays slowly along the line 1/2 + iv, so the tolerance
    # asks for A > 2000, where LewisMethod(100, 4001) was 18% off at the money (#48, FinancialCalibrator tests).
    @testset "low-variance Heston" begin
        model = HestonProcess(0.3, 0.04, 1.0, 0.04, -0.5, 0.04)
        und0, zr0 = Underlying(100.0, 0.0), ZeroRate(0.0)
        opt = FinancialMonteCarlo.EuropeanOptionSmile(1 / 6, [80.0, 100.0], [false, false])
        method = LewisMethod(1e-8)
        @test first(FinancialFFT.quadrature_grid(method.grid, method, model, und0, zr0, opt)) > 2000
        @test maximum(abs.(pricer(model, und0, zr0, method, opt) .- pricer(model, und0, zr0, CosMethod(2^14), opt))) < 1e-8
    end
    # The aliasing bound rests on this: the trapezoidal weights (#104) add copies of the damped call at the multiples of 2b
    # (b = π 2^Npow / A, the half-width of the strike grid), with weight 1, and none at the odd multiples of b, which
    # Simpson's weights added with weight -1/3. A small b makes them dominate the error, which they predict up to the
    # interpolation error.
    @testset "trapezoidal copies at the period" begin
        # b = 4.02; A = 200 keeps the interpolation error of the copies (which vary fast in k) at 4e-7 (3e-5 at A = 100)
        sigma, T, α, A, Npow = 0.2, 1.0, 0.75, 200.0, 8
        model = BlackScholesProcess(sigma)
        b = π * 2^Npow / A
        call(k) = blsprice(S0, S0 * exp(k), r, T, sigma, d)
        copies(k) = sum(exp(α * 2b * m) * call(k + 2b * m) for m = -6:6 if m != 0)
        ks = collect(range(-0.6b, 0.6b, length = 13))
        opt = FinancialMonteCarlo.EuropeanOptionSmile(T, S0 .* exp.(ks), fill(true, length(ks)))
        error = pricer(model, und, zero_rate, CarrMadanMethod(A, Npow, α), opt) .- call.(ks)
        @test maximum(abs.(error)) > 1e-2
        @test maximum(abs.(error .- copies.(ks))) < 1e-5
    end
end
