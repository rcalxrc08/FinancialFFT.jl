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
    too_few_nodes = Dict("CarrMadanMethod" => (Npow_max = 6,), "CarrMadanLewisMethod" => (Npow_max = 6,), "LewisMethod" => (N_max = 101,), "CosMethod" => (N_max = 10,))
    smiles(T) = (:vanilla => FinancialMonteCarlo.EuropeanOptionSmile(T, Ks, iscall), :binary => FinancialMonteCarlo.BinaryEuropeanOptionSmile(T, Ks, iscall))
    # the method with the size that the tolerance gives for this model and payoff
    resolved(method, model, zr, opt; und) = FinancialFFT.fixed_size(method, model, und, zr, opt)
    resolved(method::CosMethod, model, zr, opt; und) = FinancialFFT.cos_fixed_method(method, model, und, zr, opt)
    # the float type of the grid, where the method has one (COS has only a number of terms)
    grid_float_type(method) = hasproperty(method.grid, :A) ? typeof(method.grid.A) : nothing
    @testset "Black Scholes, $name, $payoff, T = $T, ε = $ε" for (name, ctor) in constructors, T in (0.1, 2.0), ε in (1e-5, 1e-9), (payoff, opt) in smiles(T)
        sigma = 0.2
        model = BlackScholesProcess(sigma)
        exact = payoff == :vanilla ? blsprice.(S0, Ks, r, T, sigma, d, iscall) : blsbin.(S0, Ks, r, T, sigma, d, iscall)
        @test maximum(abs.(pricer(model, und, zero_rate, ctor(ε), opt) .- exact)) < ε
    end
    # a number of terms that does not fit an Int (a trial point of a calibration) is an ArgumentError too, not an InexactError
    @test_throws ArgumentError pricer(VarianceGammaProcess(0.01, -1.0, 1e12), und, zero_rate, CosMethod(1e-4), EuropeanOption(0.07, 100.0))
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
    # back-end. The tail probability of the COS range comes from ε and the discounted strike: a constant too, since a dual
    # tail reached the Chernoff bracketing (FinancialCalibrator#10).
    @testset "AD, $name, ε = $ε" for (name, ctor) in constructors, ε in (1e-9, 1e-12)
        opt = EuropeanOption(1.0, 100.0)
        x = [S0, r, 0.2]
        method = ctor(ε)
        price(method) = x -> pricer(BlackScholesProcess(x[3]), Underlying(x[1], d), ZeroRate(x[2]), method, opt)
        fixed = resolved(method, BlackScholesProcess(0.2), zero_rate, opt; und = Underlying(S0, d))
        @test grid_float_type(fixed) in (Float64, nothing)
        reference = ForwardDiff.gradient(price(fixed), x)
        @test abs(reference[3] - blsvega(S0, 100.0, r, 1.0, 0.2, d)) < 1e-7
        tol = 1e-12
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
    # measured, 2026-11-26). COS on the range of each strike (#155) gains a factor of 10 to 15 every two terms, so its error
    # says little about the terms: four fewer must miss the tolerance (2 or 3 above the fewest that meet it, 2026-12-22). A
    # given grid stays the given one.
    @testset "LewisMethod(ε), error near ε, T = $T, $payoff" for T in (0.1, 2.0), (payoff, opt) in smiles(T)
        sigma, ε = 0.2, 1e-9
        exact = payoff == :vanilla ? blsprice.(S0, Ks, r, T, sigma, d, iscall) : blsbin.(S0, Ks, r, T, sigma, d, iscall)
        error = maximum(abs.(pricer(BlackScholesProcess(sigma), und, zero_rate, LewisMethod(ε), opt) .- exact))
        @test ε / 10 < error < ε
    end
    @testset "CosMethod(ε), no terms to spare, T = $T, ε = $ε, $payoff" for T in (0.1, 2.0), ε in (1e-5, 1e-9), (payoff, opt) in smiles(T)
        sigma = 0.2
        exact = payoff == :vanilla ? blsprice.(S0, Ks, r, T, sigma, d, iscall) : blsbin.(S0, Ks, r, T, sigma, d, iscall)
        error_of(method) = maximum(abs.(pricer(BlackScholesProcess(sigma), und, zero_rate, method, opt) .- exact))
        fixed = FinancialFFT.cos_fixed_method(CosMethod(ε), BlackScholesProcess(sigma), und, zero_rate, opt)
        @test error_of(fixed) < ε < error_of(CosMethod(fixed.grid.N - 4; tail = fixed.grid.tail))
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
        @test_throws DomainError CosMethod(256; tail = (1e-8, 0.0))
        @test pricer(heston, und, zero_rate, CosMethod(256; tail = (1e-9, 1e-9)), smile) == pricer(heston, und, zero_rate, CosMethod(256; tail = 1e-9), smile)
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
        # a tail above the 1e-14 of the fixed form, and below it (a tiny ε on a wide smile)
        @testset "cos_fixed_method, ε = $ε" for (ε, opt) in ((1e-8, smile), (1e-13, FinancialMonteCarlo.EuropeanOptionSmile(0.1, [50.0, 400.0], [false, true])))
            method = CosMethod(ε)
            fixed = FinancialFFT.cos_fixed_method(method, heston, und, zero_rate, opt)
            @test fixed isa CosMethod{<:FinancialFFT.CosTerms}
            # each side has its own tail, larger than that of an error of the whole strike for each path outside (#174)
            @test all(ε / (4 * maximum(opt.K) * exp(-r * opt.T)) .< fixed.grid.tail .<= 1e-4)
            @test pricer(heston, und, zero_rate, fixed, opt) == pricer(heston, und, zero_rate, method, opt)
        end
        @test FinancialFFT.cos_fixed_method(CosMethod(256), heston, und, zero_rate, smile) == CosMethod(256)
    end
    # gradient_tolerance (#148): the relative derivatives θ ∂V/∂θ in the spot, the rates and every parameter of the model, in
    # units of the price. The series of the price alone leaves them several ε off (3-20 ε here), and the range of the price alone up to a few ε (#174):
    # with a gradient tolerance the range is wider. References: a range of 1e-16 with 4096 terms, blsprice for the Hessian.
    @testset "gradient tolerance, $model_name" for (model_name, model_of, p) in (("Black Scholes", p -> BlackScholesProcess(p[1]), [0.2]), ("Variance Gamma", p -> VarianceGammaProcess(p...), [0.2, 0.03, 0.01]), ("Heston", p -> HestonProcess(p[1], p[2], 0.0, p[3], p[4], p[5]), [0.3, 0.2, 1.5, -0.7, 0.04]))
        ε = 1e-7
        smile = FinancialMonteCarlo.EuropeanOptionSmile(0.1, [70.0, 100.0, 130.0], [false, true, true])
        x = vcat([S0, r, d], p)
        prices(method, x) = pricer(model_of(x[4:end]), Underlying(x[1], x[3]), ZeroRate(x[2]), method, smile)
        relative_jacobian(method) = ForwardDiff.jacobian(z -> prices(method, x .* exp.(z)), zero(x))
        reference = CosMethod(2^12; tail = 1e-16)
        error_of(method) = maximum(abs.(relative_jacobian(method) .- relative_jacobian(reference)))
        both = CosMethod(ε; gradient_tolerance = ε)
        @test maximum(abs.(prices(both, x) .- prices(reference, x))) < ε
        @test error_of(both) < ε < error_of(CosMethod(ε))
        tail_of(method) = FinancialFFT.cos_fixed_method(method, model_of(p), und, zero_rate, smile).grid.tail
        @test all(tail_of(both) .< tail_of(CosMethod(ε)))
        @test error_of(CosMethod(2^12; tail = tail_of(both))) < ε / 2
        # a loose gradient tolerance leaves the terms of the price
        @test prices(CosMethod(ε; gradient_tolerance = 1.0), x) == prices(CosMethod(ε), x)
        total(x) = sum(prices(both, x))
        @test only(Zygote.gradient(total, x)) ≈ ForwardDiff.gradient(total, x) rtol = 1e-9
        @test mooncake_gradient(total, x) ≈ ForwardDiff.gradient(total, x) rtol = 1e-9
    end
    # Parameters that move the range or the exponent far more than their size says (#173): with a weight u + 2|ψ(u)| for each term the first case erred by 1.9 ε.
    @testset "gradient tolerance, $model_name, binary = $binary" for (model_name, model_of, p, T, K, ε) in (
        ("Kou, rare jumps down", p -> KouProcess(p...), [0.1174, 7.7147, 0.9975, 36.55, 3.167], 2.81, 148.7, 1e-3),
        ("Heston, correlation near -1", p -> HestonProcess(p[1], p[2], zero(p[1]), p[3], p[4], p[5]), [0.8, 0.2, 1.0, -0.99, 0.04], 1.0, 110.0, 1e-5),
        ("mixture of laws", p -> LogNormalMixture((p[1], p[2]), (p[3],)), [0.1, 0.5, 0.97], 0.5, 90.0, 1e-5)), binary in (true, false)
        opt = binary ? BinaryEuropeanOption(T, K, false) : EuropeanOption(T, K, false)
        x = vcat([S0, r, d], p)
        relative_gradient(method) = ForwardDiff.gradient(z -> (y = x .* exp.(z); pricer(model_of(y[4:end]), Underlying(y[1], y[3]), ZeroRate(y[2]), method, opt)), zero(x))
        @test maximum(abs, relative_gradient(CosMethod(ε; gradient_tolerance = ε)) - relative_gradient(CosMethod(2^13; tail = 1e-16))) < ε
    end
    # the second derivatives with the range of a gradient tolerance
    @testset "second derivatives with the tail of the tolerance" begin
        ε = 1e-6
        x = [S0, 0.2]
        tail = FinancialFFT.cos_fixed_method(CosMethod(ε; gradient_tolerance = ε), BlackScholesProcess(x[2]), und, zero_rate, EuropeanOption(1.0, 105.0)).grid.tail
        hessian = ForwardDiff.hessian(x -> pricer(BlackScholesProcess(x[2]), Underlying(x[1], d), zero_rate, CosMethod(256; tail = tail), EuropeanOption(1.0, 105.0)), x)
        exact = ForwardDiff.hessian(x -> blsprice(x[1], 105.0, r, 1.0, x[2], d), x)
        @test maximum(abs.(hessian .- exact) .* (x * x')) < ε
    end
    # The range of CosMethod(ε) (#174): what the periodic extension costs, not the strike for every path outside. The error of the range alone (as many terms
    # as it takes) is below ε / 2 on each model, vanilla and binary, with strikes on one side of the spot, few finite moments and a loose tolerance too, and the
    # range is shorter than that of a tail ε / 4P on each side.
    @testset "range of CosMethod(ε), $(nameof(typeof(model))), $payoff" for model in (BlackScholesProcess(0.2), MertonProcess(0.1, 0.8, -0.1, 0.15), KouProcess(0.1, 1.5, 0.3, 12.0, 2.5), KouProcess(0.1, 1.5, 0.7, 3.0, 9.0), VarianceGammaProcess(0.2, -0.1, 0.02), NormalInverseGaussianProcess(0.2, -0.1, 0.2), HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04)), payoff in (FinancialMonteCarlo.EuropeanOptionSmile, FinancialMonteCarlo.BinaryEuropeanOptionSmile)
        width(tail, opt) = ((a, b, _) = FinancialFFT.cos_range_and_terms(CosMethod(8; tail = tail).grid, model, und, zero_rate, opt); b - a)
        for T in (0.1, 2.0), ks in ([60.0, 100.0, 150.0], [40.0, 50.0], [180.0, 220.0]), ε in (1e-1, 1e-4, 1e-8)
            opt = payoff(T, ks, isodd.(eachindex(ks)))
            fixed = FinancialFFT.cos_fixed_method(CosMethod(ε), model, und, zero_rate, opt)
            reference = pricer(model, und, zero_rate, CosMethod(2^13), opt)
            @test maximum(abs.(pricer(model, und, zero_rate, CosMethod(2^13; tail = fixed.grid.tail), opt) .- reference)) < ε / 2
            @test maximum(abs.(pricer(model, und, zero_rate, fixed, opt) .- reference)) < ε
            P = payoff === FinancialMonteCarlo.EuropeanOptionSmile ? maximum(ks) : 1.0
            @test width(fixed.grid.tail, opt) <= width(min(ε / (4 * P * exp(-r * T)), 1e-4), opt) * (1 + 1e-6)
        end
    end
    @test_throws DomainError CosMethod(1e-6; gradient_tolerance = 0.0)
    @test (@inferred pricer(BlackScholesProcess(0.2), und, zero_rate, CosMethod(1e-8; gradient_tolerance = 1e-6), last(smiles(1.0)[1]))) isa Vector{Float64}
    # Variance Gamma with |φ| ~ u^(-2/3): the series of the price converges, the one of its derivative in the spot does not
    # within the largest frequency
    let model = VarianceGammaProcess(0.25, -0.15, 0.3), opt = EuropeanOption(0.1, 100.0)
        @test pricer(model, und, zero_rate, CosMethod(1e-4), opt) isa Float64
        @test_throws ArgumentError pricer(model, und, zero_rate, CosMethod(1e-4; gradient_tolerance = 1e-4), opt)
    end
    # a tolerance near the price keeps a range
    @test abs(pricer(BlackScholesProcess(0.2), Underlying(1.0, d), zero_rate, CosMethod(0.5), EuropeanOption(1.0, 1.0)) - blsprice(1.0, 1.0, r, 1.0, 0.2, d)) < 1e-2
    @test CosMethod(1e-8) isa CosMethod{<:FinancialFFT.Tolerance}
    @test (@inferred pricer(BlackScholesProcess(0.2), und, zero_rate, CosMethod(1e-8), last(smiles(1.0)[1]))) isa Vector{Float64}
    @test_throws DomainError CosMethod(-1e-8)
    # FinancialFFT#101: Kou with rare up jumps (the DAX optimum of a Kou calibration) has a range [-4.2, 32.2] at T = 1/6,
    # where CosMethod(512) errs by 1e-2 and a range outside which every path costs the strike takes 1456 terms (621 with that of #174, 2026-12-26)
    @testset "Kou with rare up jumps (#101)" begin
        model = KouProcess(0.117, 1.57, 7e-10, 1.00002, 9.12)
        opt = FinancialMonteCarlo.EuropeanOptionSmile(1 / 6, collect(70.0:5.0:130.0), collect(70.0:5.0:130.0) .>= 100.0)
        method = CosMethod(1e-9)
        @test FinancialFFT.cos_fixed_method(method, model, und, zero_rate, opt).grid.N > 512
        @test maximum(abs.(pricer(model, und, zero_rate, method, opt) .- pricer(model, und, zero_rate, LewisMethod(1e-12), opt))) < 1e-9
    end
    @test FinancialFFT.quadrature_grid(LewisMethod(600.0, 20000).grid, LewisMethod(600.0, 20000), BlackScholesProcess(0.2), und, zero_rate, EuropeanOption(1.0, 100.0)) == (600.0, 20000)
    @test LewisMethod(1e-8) isa LewisMethod{<:FinancialFFT.Tolerance}
    @test (@inferred pricer(BlackScholesProcess(0.2), und, zero_rate, LewisMethod(1e-8), last(smiles(1.0)[1]))) isa Vector{Float64}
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
    # (b = π 2^Npow / A, half of the period of the prices), with weight 1, and none at the odd multiples of b, which
    # Simpson's weights added with weight -1/3. A small b makes them dominate the error, which they predict to rounding: the sum at the
    # strikes adds nothing (#165; 4e-7 with the interpolation of before).
    @testset "trapezoidal copies at the period" begin
        # b = 4.02
        sigma, T, α, A, Npow = 0.2, 1.0, 0.75, 200.0, 8
        model = BlackScholesProcess(sigma)
        b = π * 2^Npow / A
        call(k) = blsprice(S0, S0 * exp(k), r, T, sigma, d)
        copies(k) = sum(exp(α * 2b * m) * call(k + 2b * m) for m = -6:6 if m != 0)
        ks = collect(range(-0.6b, 0.6b, length = 13))
        opt = FinancialMonteCarlo.EuropeanOptionSmile(T, S0 .* exp.(ks), fill(true, length(ks)))
        error = pricer(model, und, zero_rate, CarrMadanMethod(A, Npow, α), opt) .- call.(ks)
        @test maximum(abs.(error)) > 1e-2
        @test maximum(abs.(error .- copies.(ks))) < 1e-10
    end
    # CarrMadanLewisMethod(A, Npow) is the sum of LewisMethod on the same nodes, computed at the strikes with an FFT (gridding.jl, #165): the
    # same prices to rounding, on a grid too coarse for the model (the nodes of [0, 40) are not enough for these models), at the spot, whose log-strike is a point
    # of the grid, and at strikes beyond the period. The node at A, which only LewisMethod has, is the difference left.
    @testset "the sum of LewisMethod, $name, $payoff" for (name, model) in (("Black Scholes", BlackScholesProcess(0.4)), ("Heston", HestonProcess(0.3, 0.6, 0.0, 1.5, -0.7, 0.3))), payoff in (FinancialMonteCarlo.EuropeanOptionSmile, FinancialMonteCarlo.BinaryEuropeanOptionSmile)
        smile(FT) = payoff(FT(2), FT[1e-3, 20, 99.9, 100, 100.1, 250, 1e4], fill(true, 7))
        prices(FT, method) = pricer(FinancialMonteCarlo.with_parameters(model, FT.(collect(FinancialMonteCarlo.get_parameters(model)))), Underlying(FT(100), FT(0.01)), ZeroRate(FT(0.02)), method, smile(FT))
        relative(FT, A, Npow) = maximum(abs.(prices(FT, CarrMadanLewisMethod(FT(A), Npow)) .- prices(FT, LewisMethod(FT(A), 2^(Npow + 1) + 1))) ./ max.(1, smile(FT).K))
        @test relative(Float64, 30.0, 6) < 1e-12
        @test relative(Float64, 60.0, 3) < 1e-11
        @test relative(Float32, 30.0, 6) < 1e-4
        @test eltype(prices(Float32, CarrMadanLewisMethod(30.0f0, 6))) == Float32
    end
    # The derivatives in the strike, the first and the second, are those of the sum too: no jump at the points of the grid (1e-8 with the interpolation).
    @testset "derivatives in the strike, $(nameof(typeof(method)))" for method in (CarrMadanMethod(60.0, 10), CarrMadanLewisMethod(60.0, 10))
        price(K) = pricer(BlackScholesProcess(0.2), und, zero_rate, method, EuropeanOption(1.0, K))
        derivative(f) = K -> ForwardDiff.derivative(f, K)
        exact(K) = blsprice(S0, K, r, 1.0, 0.2, d)
        # the spot is a point of the grid, and the others are between two of them
        for K in (S0, 90.0, 111.1)
            @test abs(derivative(price)(K) - derivative(exact)(K)) < 1e-10
            @test abs(derivative(derivative(price))(K) - derivative(derivative(exact))(K)) < 1e-10
        end
    end
end
