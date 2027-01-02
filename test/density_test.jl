# The density interface, as used outside of the pricers (Vibrato, likelihood ratio method).
@testset "Densities" begin
    S0, r, T, σ, d = 100.0, 0.02, 1.1, 0.2, 0.01
    und = Underlying(S0, d)
    # exact density of log(S_T / S0) in Black Scholes
    lognormal(y, σ) = exp(-(y - (r - d - σ^2 / 2) * T)^2 / (2 * σ^2 * T)) / (σ * sqrt(2 * pi * T))
    model(σ) = BlackScholesProcess(σ)
    # the cubic interpolation of FFTDensityInverter errs by O(dx⁴) on the values, O(dx³) on the derivative in y
    @testset "$name" for (name, method, toll, rtol_dy) in (("CosDensityMethod", CosDensityMethod(), 1e-13, 1e-10), ("FFTDensityInverter", FFTDensityInverter(), 2e-13, 1e-9))
        f = density(model(σ), und, ZeroRate(r), method, T)
        @test f isa FinancialFFT.AbstractDensity
        y = collect(range(-6σ, 6σ, length = 101))
        @test maximum(abs.(f.(y) .- lognormal.(y, σ))) < toll
        # beyond the range the density is zero
        @test iszero(f(f.b + 0.1)) && iszero(f(f.a - 0.1))
        # it does not depend on S0
        @test f(0.1) == density(BlackScholesProcess(σ), Underlying(2 * S0, d), ZeroRate(r), method, T)(0.1)
        @testset "Score ∂σ log f at $k σ" for k in (-3, 0, 3)
            score = ForwardDiff.derivative(s -> log(density(model(s), und, ZeroRate(r), method, T)(k * σ)), σ)
            @test score ≈ ForwardDiff.derivative(s -> log(lognormal(k * σ, s)), σ) rtol = 1e-10
        end
        @test ForwardDiff.derivative(f, 0.1) ≈ ForwardDiff.derivative(y -> lognormal(y, σ), 0.1) rtol = rtol_dy
    end
    # the Clenshaw recurrence of a point and the broadcast of the pricer
    f = density(model(σ), und, ZeroRate(r), CosDensityMethod(), T)
    y = collect(range(-6σ, 6σ, length = 101))
    @test maximum(abs.(f.(y) .- FinancialFFT.density_values(f, y))) < 1e-13
    @testset "size and mode, $(nameof(constructor))" for constructor in (CosDensityMethod, FFTDensityInverter)
        threads = FinancialMonteCarlo.MultiThreading()
        method = constructor(12, 2^8)
        @test (method.grid.N, method.grid.M) == (12, 2^8)
        @test constructor(12, 2^8, threads) == constructor(12, 2^8; mode = threads) == FinancialMonteCarlo.with_mode(method, threads)
        @test_throws DomainError constructor(2)
        @test_throws DomainError constructor(12, 3)
    end
    @testset "$name integrates to one" for (name, process) in model_cases()
        for f in (density(process, und, ZeroRate(r), CosDensityMethod(), T), density(process, und, ZeroRate(r), FFTDensityInverter(), T))
            y = range(f.a, f.b, length = 20001)
            @test sum(f.(y)) * step(y) ≈ 1 atol = 1e-8
        end
    end
    # the FFT density on the range of COS agrees with the COS density on every model, also over a short step, where the
    # range narrows with the standard deviation. Over a short step the Variance Gamma density has a cusp at its mode,
    # which the cosine expansion does not resolve (2% with 512 terms): there the reference is a finer FFT.
    @testset "FFTDensityInverter, $name, T = $τ" for (name, process) in model_cases(), τ in (T, 0.01)
        f = density(process, und, ZeroRate(r), FFTDensityInverter(), τ)
        has_cusp = process isa VarianceGammaProcess && τ < T
        g = has_cusp ? density(process, und, ZeroRate(r), FFTDensityInverter(18), τ) : density(process, und, ZeroRate(r), CosDensityMethod(512), τ)
        y = range(f.a, f.b, length = 2001)
        @test maximum(abs.(f.(y) .- g.(y))) < (has_cusp ? 1e-3 : 1e-9) * maximum(g.(y))
    end
    # the transform of fft_density_values: FFTW's brfft, and FFTA's for other floats, on any length
    @testset "brfft_mod, $FT, n = $n" for FT in (Float32, Float64, BigFloat), n in (8, 64, 1024, 1000, 999)
        x = Complex{FT}.(randn(ComplexF64, div(n, 2) + 1))
        y = FinancialFFT.brfft_mod(x, n)
        @test eltype(y) == FT
        # FFTW in Float64 as the reference: its rounding bounds the error for BigFloat
        @test maximum(abs.(y .- FinancialFFT.brfft(ComplexF64.(x), n))) < 2 * max(eps(FT), eps(Float64)) * sum(abs.(x))
    end
    @testset "density_values of $name" for (name, method) in ("CosDensityMethod" => CosDensityMethod(), "FFTDensityInverter" => FFTDensityInverter())
        f = density(model(σ), und, ZeroRate(r), method, T)
        y = [f.a - 0.1, -0.3, 0.0, 0.1, 0.25, f.b + 0.1]
        @test maximum(abs.(FinancialFFT.density_values(f, y) .- f.(y))) < 1e-12
        # points that are not an Array (a range, a view, a matrix of nodes × strikes as the pricers pass): CosDensity takes
        # its broadcast kernel there, the one of the GPU (#78), with the shape of the points
        for points in (range(f.a - 0.1, f.b + 0.1, length = 41), view(y, 2:5), reshape(collect(range(-0.4, 0.4, length = 12)), 4, 3))
            values = FinancialFFT.density_values(f, points)
            @test size(values) == size(points)
            @test maximum(abs.(values .- f.(points))) < 1e-12
        end
    end
    # Scores of the FFT density with every AD back-end, at a point and at an array of points (gathers, whose pullback
    # is a scatter): the grid is a constant for differentiation in all of them.
    @testset "FFTDensityInverter scores, $backend" for backend in ("DualNumbers", "HyperDualNumbers", "TaylorSeries", "ForwardDiff", "ReverseDiff", "Zygote", "Mooncake")
        k = 3σ
        y = [-2σ, 0.0, k]
        score(s) = log(density(model(s[1]), und, ZeroRate(r), FFTDensityInverter(), T)(k))
        scores(s) = sum(log.(FinancialFFT.density_values(density(model(s[1]), und, ZeroRate(r), FFTDensityInverter(), T), y)))
        exact = ForwardDiff.derivative(s -> log(lognormal(k, s)), σ)
        exact_sum = sum(ForwardDiff.derivative(s -> log(lognormal(x, s)), σ) for x in y)
        gradient = Dict("DualNumbers" => h -> DualNumbers.epsilon(h([Dual(σ, 1.0)])), "HyperDualNumbers" => h -> HyperDualNumbers.epsilon1(h([Hyper(σ, 1.0, 1.0, 0.0)])), "TaylorSeries" => h -> TaylorSeries.getcoeff(h([σ + Taylor1(1)]), 1), "ForwardDiff" => h -> ForwardDiff.gradient(h, [σ])[1], "ReverseDiff" => h -> ReverseDiff.gradient(h, [σ])[1], "Zygote" => h -> Zygote.gradient(h, [σ])[1][1], "Mooncake" => h -> mooncake_gradient(h, [σ])[1])[backend]
        @test gradient(score) ≈ exact rtol = 1e-10
        @test gradient(scores) ≈ exact_sum rtol = 1e-10
    end
    # Scores of the COS density, at a point (the scalar Clenshaw sum and its rules: ChainRules for Zygote, Mooncake's
    # own) and at an array of points, against ForwardDiff on the same density
    @testset "CosDensity scores, $backend" for backend in ("ReverseDiff", "Zygote", "Mooncake")
        y = [-2σ, 0.0, 3σ]
        score(s) = log(density(model(s[1]), und, ZeroRate(r), CosDensityMethod(), T)(3σ))
        scores(s) = sum(log.(FinancialFFT.density_values(density(model(s[1]), und, ZeroRate(r), CosDensityMethod(), T), y)))
        gradient = Dict("ReverseDiff" => h -> ReverseDiff.gradient(h, [σ])[1], "Zygote" => h -> Zygote.gradient(h, [σ])[1][1], "Mooncake" => h -> mooncake_gradient(h, [σ])[1])[backend]
        @test gradient(score) ≈ ForwardDiff.gradient(score, [σ])[1] rtol = 1e-10
        @test gradient(scores) ≈ ForwardDiff.gradient(scores, [σ])[1] rtol = 1e-10
    end
    # In Float32, against ForwardDiff on the same density: the constants of the grid (#189) keep the type.
    @testset "$(nameof(typeof(method))) scores in Float32, $backend" for method in (FFTDensityInverter(), CosDensityMethod()), (backend, gradient) in ("Zygote" => (h, x) -> Zygote.gradient(h, x)[1], "Mooncake" => mooncake_gradient)
        f32(s) = density(MertonProcess(s[1], s[2], 0.03f0, 0.02f0), Underlying(100.0f0, 0.01f0), ZeroRate(0.02f0), method, 1.0f0)
        x0 = Float32[0.2, 5]
        for score in (s -> log(f32(s)(0.1f0)), s -> sum(log.(FinancialFFT.density_values(f32(s), Float32[-0.4, 0, 0.6]))))
            @test score(x0) isa Float32
            @test gradient(score, x0) ≈ ForwardDiff.gradient(score, x0) rtol = 1e-4
        end
    end
    # FFTDensityInverter prices with the density it returns
    @test pricer(model(σ), und, ZeroRate(r), FFTDensityInverter(), EuropeanOption(T, 105.0)) ≈ pricer(model(σ), und, ZeroRate(r), CosDensityMethod(), EuropeanOption(T, 105.0)) atol = 1e-9
    @test_throws MethodError density(model(σ), und, ZeroRate(r), LewisMethod(600.0, 20000), T)
end
