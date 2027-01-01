# Enzyme (#62), through the EnzymeCore extension: gradients with respect to (S0, K, r, T, σ, d), in forward and reverse
# mode, against the gradient of blsprice / blsbin. Enzyme is loaded by this suite only.
using Enzyme

# The pricer of fft_bs_pricer, type stable for Enzyme, which fails on the Union of payoff types that build_payoff returns
# for a kind known at run time only, and on the splatting call f(x...): the kind is a type, the arguments indexed.
enzyme_payoff(::Val{:european}, T, K, iscall) = EuropeanOption(T, K, iscall)
enzyme_payoff(::Val{:binary}, T, K, iscall) = BinaryEuropeanOption(T, K, iscall)
enzyme_payoff(::Val{:european_smile}, T, K, iscall) = FinancialMonteCarlo.EuropeanOptionSmile(T, [K], [iscall])
enzyme_payoff(::Val{:binary_smile}, T, K, iscall) = FinancialMonteCarlo.BinaryEuropeanOptionSmile(T, [K], [iscall])
enzyme_bs_pricer(method, kind::Val, iscall) = x -> first(pricer(BlackScholesProcess(x[5]), Underlying(x[1], x[6]), ZeroRate(x[3]), method, enzyme_payoff(kind, x[4], x[2], iscall)))

@testset "Enzyme" begin
    args = bs_args()
    @test !isnothing(Base.get_extension(FinancialFFT, :FinancialFFTEnzymeCoreExt))
    for case in METHOD_CASES, (kind, toll) in case.payoffs, iscall in (true, false)
        price = enzyme_bs_pricer(case.method, Val(kind), iscall)
        g = analytic_bs_pricer(kind, iscall)
        reference = ForwardDiff.gradient(x -> g(x...), args)
        @testset "$(case.name) $kind $(iscall ? "call" : "put") $mode_name" for (mode_name, mode) in ("Forward" => Enzyme.Forward, "Reverse" => Enzyme.Reverse)
            test_within(() -> max_abs_diff(collect(only(Enzyme.gradient(mode, Const(price), args))), reference), toll.enzyme)
        end
    end
    # LewisMethod(ε) and CosMethod(ε): the size comes from fixed_size, inactive for Enzyme (#48)
    @testset "$(nameof(typeof(method)))(ε) $(kind) $mode_name" for method in (LewisMethod(1e-10), CosMethod(1e-10)), kind in (:european, :binary), (mode_name, mode) in ("Forward" => Enzyme.Forward, "Reverse" => Enzyme.Reverse)
        price = enzyme_bs_pricer(method, Val(kind), true)
        g = analytic_bs_pricer(kind, true)
        reference = ForwardDiff.gradient(x -> g(x...), args)
        test_within(() -> max_abs_diff(collect(only(Enzyme.gradient(mode, Const(price), args))), reference), 1e-7)
    end
    # CosMethod differentiates its range (#64, D-016): at N = 64 the gradient is that of the price as computed.
    @testset "CosMethod(64), Heston smile, $mode_name (#64)" for (mode_name, mode) in ("Forward" => Enzyme.Forward, "Reverse" => Enzyme.Reverse)
        Ks = collect(60.0:10.0:160.0)
        smile = FinancialMonteCarlo.EuropeanOptionSmile(1.0, Ks, Ks .>= 100.0)
        price(x) = sum(pricer(HestonProcess(x[3], x[4], 0.0, x[5], x[6], x[7]), Underlying(x[1], 0.01), ZeroRate(x[2]), CosMethod(64), smile))
        x0 = [100.0, 0.02, 0.3, 0.2, 1.5, -0.7, 0.04]
        @test only(Enzyme.gradient(mode, Const(price), x0)) ≈ ForwardDiff.gradient(price, x0) rtol = 1e-12
    end
    # 40 directions in one batch: map over a tuple of 32 or more has no inferred result, and Enzyme rejects a rule that returns one.
    @testset "$(nameof(typeof(method))), gradient in 40 strikes" for method in (CosMethod(64), LewisMethod(100.0, 1001), CarrMadanMethod(100.0, 10))
        Ks = collect(range(80.0, 120.0, 40))
        price(K) = sum(pricer(HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04), Underlying(100.0, 0.01), ZeroRate(0.02), method, FinancialMonteCarlo.EuropeanOptionSmile(1.0, K, Ks .>= 100.0)))
        @test collect(only(Enzyme.gradient(Enzyme.Forward, Const(price), Ks))) ≈ ForwardDiff.gradient(price, Ks) rtol = 1e-11
    end
    # The rule of the exponents (D-039): in every parameter and the maturity, in the first parameter, and in the spot alone, where the exponent is constant.
    @testset "$(model.name) $(nameof(typeof(method))), $inputs, $mode_name" for model in PARAMETRIC_MODELS, method in (CosMethod(128), LewisMethod(100.0, 1001)), inputs in ("all", "first", "spot"), (mode_name, mode) in ("Forward" => Enzyme.Forward, "Reverse" => Enzyme.Reverse)
        build, p0 = model.build, model.x0
        value(process, S0, T) = pricer(process, Underlying(S0, 0.01), ZeroRate(0.02), method, EuropeanOption(T, 105.0))
        price, x0 = if inputs == "all"
            (x -> value(build(x), 100.0, x[end])), [p0; 0.8]
        elseif inputs == "first"
            (x -> value(build([x[1]; p0[2:end]]), 100.0, 0.8)), p0[1:1]
        else
            (x -> value(build(p0), x[1], 0.8)), [100.0]
        end
        @test only(Enzyme.gradient(mode, Const(price), x0)) ≈ ForwardDiff.gradient(price, x0) rtol = 1e-10
    end
    # CosMethod outside SerialMode: the path of the GPU on arrays of the host, one for an option and one for a smile (#155). A
    # guard on the frequency u = 0 in the vanilla smile gave a NaN in reverse mode (an ifelse).
    @testset "CosMethod(24), MultiThreading, $(nameof(option_type)), $shape, $mode_name (#155)" for (option_type, smile_type) in ((EuropeanOption, FinancialMonteCarlo.EuropeanOptionSmile), (BinaryEuropeanOption, FinancialMonteCarlo.BinaryEuropeanOptionSmile)), shape in ("option", "smile"), (mode_name, mode) in ("Forward" => Enzyme.Forward, "Reverse" => Enzyme.Reverse)
        Ks = collect(70.0:5.0:130.0)
        payoff = shape == "option" ? option_type(0.1, 105.0) : smile_type(0.1, Ks, Ks .>= 100.0)
        method = CosMethod(24; mode = FinancialMonteCarlo.MultiThreading())
        price(x) = sum(pricer(BlackScholesProcess(x[4]), Underlying(x[1], x[3]), ZeroRate(x[2]), method, payoff))
        x0 = [100.0, 0.02, 0.01, 0.2]
        @test only(Enzyme.gradient(mode, Const(price), x0)) ≈ ForwardDiff.gradient(price, x0) rtol = 1e-11
    end
    # Enzyme over ForwardDiff, as in the implicit derivatives of FinancialCalibrator. The COS payoff has no min or max of dual
    # numbers for it (0.11.3). A smile holds constant arrays: runtime activity.
    @testset "Enzyme $mode_name over ForwardDiff, CosMethod(64), $shape" for shape in ("option", "smile"), (mode_name, mode) in ("Forward" => Enzyme.Forward, "Reverse" => Enzyme.Reverse)
        Ks = collect(70.0:10.0:130.0)
        payoff = shape == "option" ? EuropeanOption(0.5, 105.0) : FinancialMonteCarlo.EuropeanOptionSmile(0.5, Ks, Ks .>= 100.0)
        price(x) = sum(pricer(BlackScholesProcess(x[3]), Underlying(x[1], 0.01), ZeroRate(x[2]), CosMethod(64), payoff))
        gradient_sum(x) = sum(ForwardDiff.gradient(price, x))
        x0 = [100.0, 0.02, 0.2]
        @test only(Enzyme.gradient(Enzyme.set_runtime_activity(mode), Const(gradient_sum), x0)) ≈ vec(sum(ForwardDiff.hessian(price, x0); dims = 1)) rtol = 1e-10
    end
    # Float32 Heston (complex sqrt and inv of ComplexF32): wrong without an error until Enzyme 0.13.222
    # (EnzymeAD/Enzyme.jl#4108). Against ForwardDiff in Float32, so within the rounding of Float32.
    @testset "Float32 Heston $(nameof(typeof(method))) $mode_name (Enzyme#4108)" for method in (CosMethod(256), LewisMethod(1.0f-4)), (mode_name, mode) in ("Forward" => Enzyme.Forward, "Reverse" => Enzyme.Reverse)
        price32(x) = pricer(HestonProcess(x[1], x[2], zero(x[1]), x[3], x[4], x[5]), Underlying(100.0f0, 0.01f0), ZeroRate(0.02f0), method, EuropeanOption(1.0f0, 100.0f0))
        x0 = Float32[0.3, 0.2, 2.0, -0.5, 0.04]
        @test only(Enzyme.gradient(mode, Const(price32), x0)) ≈ ForwardDiff.gradient(price32, x0) rtol = 1e-3
    end
    # With set_runtime_activity an array constant only at run time comes to the rule of the transform with itself as its shadow: the rule must not
    # write there (the data of the caller), nor take it for a tangent.
    @testset "the transform of an array constant at run time, $mode_name, constant = $constant" for (mode_name, mode) in ("Forward" => Enzyme.Forward, "Reverse" => Enzyme.Reverse), constant in (true, false)
        pick(constant, data, buffer) = constant ? data : buffer
        function energy(p, data, constant)
            spectrum = pick(constant, data, fill(complex(p[1]), length(data)))::Vector{Complex{eltype(p)}}
            return p[1] * sum(abs2, FinancialFFT.brfft_mod(spectrum, 2 * length(data) - 2)) + p[2]
        end
        p, data = [0.3, 0.1], [1.0 + 0.0im, 0.5 + 0.1im, 0.25 + 0.0im]
        kept = copy(data)
        reference = ForwardDiff.gradient(q -> energy(q, data .+ zero(eltype(q)), constant), p)
        @test collect(Enzyme.gradient(Enzyme.set_runtime_activity(mode), energy, p, Const(data), Const(constant))[1]) ≈ reference rtol = 1e-12
        @test data == kept
    end
    # Scores of the densities, at a point and at an array of points, against ForwardDiff.
    y = collect(range(-0.5, 0.5, length = 11))
    @testset "$(nameof(typeof(method))) $task $mode_name" for method in (FFTDensityInverter(), CosDensityMethod()), task in ("f(y)", "density_values"), (mode_name, mode) in ("Forward" => Enzyme.Forward, "Reverse" => Enzyme.Reverse)
        merton(s) = MertonProcess(s[1], 5.0, 0.03, 0.02)
        score = task == "f(y)" ? (s -> log(density(merton(s), Underlying(100.0, 0.01), ZeroRate(0.02), method, 1.0)(0.1))) : (s -> sum(log.(FinancialFFT.density_values(density(merton(s), Underlying(100.0, 0.01), ZeroRate(0.02), method, 1.0), y))))
        @test only(Enzyme.gradient(mode, Const(score), [0.2])) ≈ ForwardDiff.gradient(score, [0.2]) rtol = 1e-10
    end
end
