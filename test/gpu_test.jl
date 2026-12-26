# GPU execution in CudaMode. Not in SUITES, since GitHub CI has no GPU: on a machine with a CUDA GPU run
#     Pkg.test("FinancialFFT"; test_args = ["gpu"])
# which adds CUDA to the test environment (see runtests.jl). The mode is part of the method (with_mode); the strikes of a smile
# can be on either device. ReverseDiff is not supported on the GPU; Mooncake (0.5.74) differentiates every method (#63),
# with the tolerance `mooncake_gpu` of cases.jl.
using CUDA

function gpu_payoff(kind, T, K, iscall)
    kind == :european_smile && return FinancialMonteCarlo.EuropeanOptionSmile(T, CuArray([K]), CuArray([iscall]))
    kind == :binary_smile && return FinancialMonteCarlo.BinaryEuropeanOptionSmile(T, CuArray([K]), CuArray([iscall]))
    return build_payoff(kind, T, K, iscall)
end

# A smile has a single strike here: its prices are summed, since scalar indexing is disallowed on the GPU.
function gpu_bs_pricer(method, kind, iscall)
    return function (S0, K, r, T, sigma, d)
        price = pricer(BlackScholesProcess(sigma), Underlying(S0, d), ZeroRate(r), FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.CudaMode()), gpu_payoff(kind, T, K, iscall))
        return price isa AbstractArray ? sum(price) : price
    end
end

@testset "GPU" begin
    @test !isnothing(Base.get_extension(FinancialFFT, :FinancialFFTCUDAExt))
    if !CUDA.functional()
        @warn "No functional CUDA GPU: only the loading of the extension is tested."
    else

        # Prices and gradients with respect to (S0, K, r, T, σ, d), with the tolerances of the CPU suites.
        @testset "Black Scholes vs FinancialToolbox" begin
            args = bs_args()
            for case in METHOD_CASES, (kind, toll) in case.payoffs, iscall in (true, false)
                f = gpu_bs_pricer(case.method, kind, iscall)
                g = analytic_bs_pricer(kind, iscall)
                reference = ForwardDiff.gradient(x -> g(x...), args)
                @testset "$(case.name) $kind $(iscall ? "call" : "put")" begin
                    @testset "Float64" begin
                        test_within(() -> abs(f(args...) - g(args...)), toll.price)
                    end
                    @testset "ForwardDiff" begin
                        test_within(() -> max_abs_diff(ForwardDiff.gradient(x -> f(x...), args), reference), toll.forwarddiff)
                    end
                    @testset "Zygote" begin
                        test_within(() -> max_abs_diff([something(x, 0.0) for x in Zygote.gradient(f, args...)], reference), toll.zygote)
                    end
                    @testset "Mooncake" begin
                        test_within(() -> max_abs_diff(mooncake_gradient(x -> f(x...), args), reference), toll.mooncake_gpu)
                    end
                end
            end
        end

        # The pricing plans (FinancialMonteCarlo.jl#94), their nodes and weights on the device.
        @testset "Plans" begin
            und, zero_rate, T, K = Underlying(100.0, 0.01), ZeroRate(0.02), 1.0, 105.0
            tolerances = (LewisMethod(1e-6), CosMethod(1e-6), CarrMadanMethod(1e-4), CarrMadanLewisMethod(1e-4))
            methods = [FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.CudaMode()) for method in (Any[case.method for case in METHOD_CASES]..., tolerances...)]
            for (model_name, model) in model_cases(), method in methods
                plan = init(method, model, und, zero_rate)
                @testset "$model_name $(nameof(typeof(method))) $kind" for kind in (:european_smile, :binary_smile)
                    payoff = gpu_payoff(kind, T, K, true)
                    @test sum(solve(with_model(plan, model), payoff)) ≈ sum(pricer(model, und, zero_rate, method, payoff)) rtol = 1e-12
                end
            end
            # The derivatives on a plan made for the same model: on that of another one a tolerance keeps the sizes chosen there
            # (widen!), and the derivatives agree with those of pricer only as far as the tolerance goes.
            for method in methods
                plan = init(method, BlackScholesProcess(0.2), und, zero_rate)
                @testset "ForwardDiff, Black Scholes $(nameof(typeof(method))) $kind" for kind in (:european_smile, :binary_smile)
                    payoff = gpu_payoff(kind, T, K, true)
                    gradient(price) = ForwardDiff.derivative(s -> sum(price(BlackScholesProcess(s))), 0.2)
                    @test gradient(m -> solve(with_model(plan, m), payoff)) ≈ gradient(m -> pricer(m, und, zero_rate, method, payoff)) rtol = 1e-9
                end
            end
        end

        # The characteristic exponents of the other models, evaluated on the device.
        @testset "Other models, GPU vs CPU" begin
            S0, r, d, T, K = 100.0, 0.02, 0.01, 1.0, 105.0
            und = Underlying(S0, d)
            for (model_name, model) in model_cases(), case in METHOD_CASES, kind in keys(case.payoffs)
                method = case.method
                @testset "$model_name $(case.name) $kind" begin
                    gpu_price = sum(pricer(model, und, ZeroRate(r), FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.CudaMode()), gpu_payoff(kind, T, K, true)))
                    cpu_price = sum(pricer(model, und, ZeroRate(r), method, build_payoff(kind, T, K, true)))
                    @test abs(gpu_price - cpu_price) < 1e-10
                end
            end
        end

        # Densities computed and evaluated on the device, against the CPU; scores with ForwardDiff and Zygote.
        @testset "Densities, GPU vs CPU" begin
            r, d, T, σ = 0.02, 0.01, 1.1, 0.2
            und = Underlying(100.0, d)
            y = collect(range(-1.0, 1.0, length = 101))
            y_cu = CuArray(y)
            for (name, method) in ("FFTDensityInverter" => FFTDensityInverter(), "CosDensityMethod" => CosDensityMethod())
                @testset "$name $model_name" for (model_name, model) in vcat(["BlackScholes" => BlackScholesProcess(σ)], model_cases())
                    f_gpu = density(model, und, ZeroRate(r), FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.CudaMode()), T)
                    f_cpu = density(model, und, ZeroRate(r), method, T)
                    @test max_abs_diff(Array(FinancialFFT.density_values(f_gpu, y_cu)), f_cpu.(y)) < 1e-12
                end
                scores(s, mode, points) = sum(log.(FinancialFFT.density_values(density(BlackScholesProcess(s[1]), Underlying(100.0, d), ZeroRate(r), FinancialMonteCarlo.with_mode(method, mode), T), points)))
                reference = ForwardDiff.gradient(s -> scores(s, FinancialMonteCarlo.SerialMode(), y), [σ])
                @testset "$name ForwardDiff" begin
                    @test ForwardDiff.gradient(s -> scores(s, FinancialMonteCarlo.CudaMode(), y_cu), [σ]) ≈ reference rtol = 1e-10
                end
                @testset "$name Zygote" begin
                    @test Zygote.gradient(s -> scores(s, FinancialMonteCarlo.CudaMode(), y_cu), [σ])[1] ≈ reference rtol = 1e-10
                end
            end
            # a density computed on the device is evaluated on the host after adapt
            f_gpu = density(BlackScholesProcess(σ), Underlying(100.0, d), ZeroRate(r), FFTDensityInverter(; mode = FinancialMonteCarlo.CudaMode()), T)
            @test FinancialFFT.adapt(Array, f_gpu)(0.1) ≈ density(BlackScholesProcess(σ), Underlying(100.0, d), ZeroRate(r), FFTDensityInverter(), T)(0.1) rtol = 1e-12
        end

        # The shape of a calibration loss, in the number type to use on a small GPU: Heston has reverse rules of its own there (#160).
        @testset "Float32 gradients of a Heston smile, GPU vs CPU" begin
            Ks, calls = collect(80.0:10.0:120.0), [true, false, true, false, true]
            x = [100.0, 0.02, 0.3, 0.2, 1.5, -0.7, 0.04]
            smile_sum(method, payoff) = x -> sum(pricer(HestonProcess(x[3], x[4], zero(x[3]), x[5], x[6], x[7]), Underlying(x[1], oftype(x[1], 0.01)), ZeroRate(x[2]), method, payoff))
            # 1.1e-3 is the rounding of the Carr-Madan transform of 2^19 points for a binary, on the CPU too
            toll = 2e-3
            # the default reference of a control variate, in the number type of the model
            in_float32(method) = method
            in_float32(method::ControlVariate) = ControlVariate(method.method)
            for (kind, smile_type, backends) in ((:european_smile, FinancialMonteCarlo.EuropeanOptionSmile, ("ForwardDiff" => ForwardDiff.gradient, "Zygote" => (f, x) -> Zygote.gradient(f, x)[1], "Mooncake" => mooncake_gradient)), (:binary_smile, FinancialMonteCarlo.BinaryEuropeanOptionSmile, ("Zygote" => (f, x) -> Zygote.gradient(f, x)[1],)))
                @testset "$(case.name) $kind" for case in filter(case -> haskey(case.payoffs, kind), METHOD_CASES)
                    method = in_float32(case.method)
                    reference = ForwardDiff.gradient(smile_sum(method, smile_type(1.0, Ks, calls)), x)
                    f = smile_sum(FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.CudaMode()), smile_type(1.0f0, CuArray(Float32.(Ks)), CuArray(calls)))
                    @testset "$name" for (name, gradient) in backends
                        @test max_abs_diff(gradient(f, Float32.(x)), reference) < toll * maximum(abs, reference)
                    end
                end
            end
        end

        @testset "Smiles, GPU vs CPU" begin
            model = MertonProcess(0.2, 5.0, 0.03, 0.02)
            zero_rate = ZeroRate(0.02)
            Ks = [80.0, 90.0, 100.0, 110.0, 120.0]
            calls = [true, false, true, false, true]
            @testset "Smiles, $(case.name)" for case in filter(case -> haskey(case.payoffs, :european_smile), METHOD_CASES)
                method = case.method
                smile = FinancialMonteCarlo.EuropeanOptionSmile(1.0, CuArray(Ks), CuArray(calls))
                cpu = pricer(model, Underlying(100.0, 0.01), zero_rate, method, FinancialMonteCarlo.EuropeanOptionSmile(1.0, Ks, calls))
                @test max_abs_diff(Array(pricer(model, Underlying(100.0, 0.01), zero_rate, FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.CudaMode()), smile)), cpu) < 1e-10
                # the strikes go to the device of the mode, wherever they are
                host_smile = FinancialMonteCarlo.EuropeanOptionSmile(1.0, Ks, calls)
                gpu_prices = pricer(model, Underlying(100.0, 0.01), zero_rate, FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.CudaMode()), host_smile)
                @test gpu_prices isa CuArray
                @test max_abs_diff(Array(gpu_prices), cpu) < 1e-10
                serial_prices = pricer(model, Underlying(100.0, 0.01), zero_rate, method, smile)
                @test serial_prices isa Array
                @test max_abs_diff(serial_prices, cpu) < 1e-12
            end
        end
    end
end
