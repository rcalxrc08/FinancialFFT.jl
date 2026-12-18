# Prices keep the floating-point type of the inputs: no Float64 constant of a method promotes Float32 or BigFloat.
# The FFT methods transform BigFloat with FFTA. In BigFloat the truncation range of the COS methods
# is wider (its tail probability is scaled by the machine epsilon), so CosDensityMethod has a larger Simpson error.
@testset "Floating-point types" begin
    type_methods = ["LewisMethod" => LewisMethod(600.0, 2000), "CosMethod" => CosMethod(2^8), "CarrMadanLewisMethod" => CarrMadanLewisMethod(600.0, 12), "CarrMadanMethod" => CarrMadanMethod(400.0, 12), "FFTDensityInverter" => FFTDensityInverter(12, 2^8), "CosDensityMethod" => CosDensityMethod(64, 2^8)]
    type_payoffs(Tn) = [EuropeanOption(Tn(1), Tn(100)), BinaryEuropeanOption(Tn(1), Tn(95), false), FinancialMonteCarlo.EuropeanOptionSmile(Tn(1), Tn[90, 110], [true, false]), FinancialMonteCarlo.BinaryEuropeanOptionSmile(Tn(1), Tn[90, 110], [true, false])]
    type_model(Tn) = MertonProcess(Tn(0.2), Tn(5), Tn(0.03), Tn(0.02))
    type_und(Tn) = Underlying(Tn(100), Tn(0.01))
    setprecision(BigFloat, 128) do
        @testset "$name" for (name, method) in type_methods
            for (opt64, opt32, optbig) in zip(type_payoffs(Float64), type_payoffs(Float32), type_payoffs(BigFloat))
                price64 = pricer(type_model(Float64), type_und(Float64), ZeroRate(0.02), method, opt64)
                price32 = pricer(type_model(Float32), type_und(Float32), ZeroRate(0.02f0), method, opt32)
                pricebig = pricer(type_model(BigFloat), type_und(BigFloat), ZeroRate(BigFloat(0.02)), method, optbig)
                @test eltype(price32) == Float32
                @test eltype(pricebig) == BigFloat
                @test max_abs_diff(price32, price64) < 1e-3
                @test max_abs_diff(pricebig, price64) < (name in ("CosDensityMethod", "FFTDensityInverter") ? 1e-6 : 1e-11)
            end
        end
        # BigFloat derivatives through the FFTs of FFTA, out of place (the extensions of the forward back-ends wrap its plan
        # for their fft!), against Float64: the delta.
        @testset "$name, BigFloat derivatives, $backend" for (name, method) in type_methods[3:5], backend in ("ForwardDiff", "DualNumbers", "HyperDualNumbers", "TaylorSeries", "Zygote")
            price(s, Tn) = pricer(MertonProcess(Tn(0.2), Tn(5), Tn(0.03), Tn(0.02)), Underlying(s, Tn(0.01)), ZeroRate(Tn(0.02)), method, EuropeanOption(Tn(1), Tn(100)))
            derivative = Dict("ForwardDiff" => (f, s) -> ForwardDiff.derivative(f, s), "DualNumbers" => (f, s) -> DualNumbers.epsilon(f(Dual(s, one(s)))), "HyperDualNumbers" => (f, s) -> HyperDualNumbers.eps1(f(hyper(s, one(s), one(s), zero(s)))), "TaylorSeries" => (f, s) -> TaylorSeries.getcoeff(f(s + Taylor1(typeof(s), 1)), 1), "Zygote" => (f, s) -> Zygote.gradient(f, s)[1])[backend]
            deltabig = derivative(s -> price(s, BigFloat), BigFloat(100))
            @test deltabig isa BigFloat
            @test abs(deltabig - derivative(s -> price(s, Float64), 100.0)) < 1e-9
        end
    end
    # Type stability: the prices and the densities are inferred (a variable assigned both inside a closure of
    # @ignore_derivatives and outside of it is boxed, and hides every type after it).
    # Julia 1.10 infers Any for some prices (nested broadcasts, #137): there only the type of the value is checked.
    @testset "Inferred, $(case.name)" for case in METHOD_CASES
        model, zero_rate = type_model(Float64), ZeroRate(0.02)
        for opt in type_payoffs(Float64)
            price = VERSION < v"1.11" ? pricer(model, type_und(Float64), zero_rate, case.method, opt) : @inferred(pricer(model, type_und(Float64), zero_rate, case.method, opt))
            @test price isa Union{Float64, Vector{Float64}}
        end
        if case.method isa FinancialFFT.AbstractDensityMethod
            # the coefficients of the COS density are not inferred on Julia 1.10 (#137)
            if case.method isa CosDensityMethod && VERSION < v"1.11"
                @test_broken (@inferred density(model, type_und(Float64), zero_rate, case.method, 1.0)) isa FinancialFFT.CosDensity
                f = density(model, type_und(Float64), zero_rate, case.method, 1.0)
            else
                f = @inferred density(model, type_und(Float64), zero_rate, case.method, 1.0)
            end
            @test (@inferred FinancialFFT.density_values(f, [-0.1, 0.0, 0.1])) isa Vector{Float64}
        end
    end
    # No subnormals (#96, D-012): exp_or_zero is exactly zero below sqrt(floatmin) and exp above, for real and complex
    # arguments and dual numbers; clenshaw_trim drops only a tail below floatmin / eps.
    @testset "exp_or_zero and clenshaw_trim" begin
        for T in (Float32, Float64)
            cut = log(floatmin(T)) / 2
            @test FinancialFFT.exp_or_zero(T(cut - 1)) === zero(T)
            @test FinancialFFT.exp_or_zero(T(cut + 1)) == exp(T(cut + 1))
            @test FinancialFFT.exp_or_zero(complex(T(cut - 1), T(2))) === zero(Complex{T})
            @test FinancialFFT.exp_or_zero(complex(T(-1), T(2))) == exp(complex(T(-1), T(2)))
            @test (@inferred FinancialFFT.exp_or_zero(T(-3))) isa T
            d = FinancialFFT.exp_or_zero(ForwardDiff.Dual(T(cut - 1), one(T)))
            @test ForwardDiff.value(d) == 0 && ForwardDiff.partials(d)[1] == 0
            @test !issubnormal(FinancialFFT.exp_or_zero(T(cut - 1) / 2))
            c = T[1, 0.5, 1e-3, floatmin(T), 0, 0]
            @test length(FinancialFFT.clenshaw_trim(c)) == 3
            c_re, c_im = FinancialFFT.clenshaw_trim(c, T[0, 0, 0, 0, 1, 0])
            @test length(c_re) == length(c_im) == 5
        end
    end
end
