# Enzyme (#62), through the EnzymeCore extension: gradients with respect to (S0, K, r, T, σ, d), in forward and reverse
# mode, against the gradient of blsprice / blsbin. Enzyme is loaded by this suite only.
using Enzyme

# Julia 1.10 (the LTS) infers less of the Lewis and Carr-Madan-Lewis sizing paths, and Enzyme's forward mode then asks
# for runtime activity (#137); 1.11 and later need none
const ENZYME_FORWARD = VERSION < v"1.11" ? Enzyme.set_runtime_activity(Enzyme.Forward) : Enzyme.Forward

# The pricer of fft_bs_pricer, type stable for Enzyme, which fails on the Union of payoff types that build_payoff returns
# for a kind known at run time only, and on the splatting call f(x...): the kind is a type, the arguments indexed.
enzyme_payoff(::Val{:european}, T, K, iscall) = EuropeanOption(T, K, iscall)
enzyme_payoff(::Val{:binary}, T, K, iscall) = BinaryEuropeanOption(T, K, iscall)
enzyme_payoff(::Val{:european_smile}, T, K, iscall) = FinancialMonteCarlo.EuropeanOptionSmile(T, [K], [iscall])
enzyme_payoff(::Val{:binary_smile}, T, K, iscall) = FinancialMonteCarlo.BinaryEuropeanOptionSmile(T, [K], [iscall])
enzyme_bs_pricer(method, kind::Val, iscall) = x -> first(pricer(BlackScholesProcess(x[5]), Underlying(x[1], x[6]), ZeroRate(x[3]), method, enzyme_payoff(kind, x[4], x[2], iscall)))

# Julia 1.10 does not infer the coefficients of the COS density (a nested broadcast), and Enzyme fails on the dynamic
# call there (jl_call calling convention): CosDensityMethod is broken with Enzyme on 1.10 (#137). A scalar kernel fixed
# it but made Zygote 1.2x slower everywhere (#142).
enzyme_cos_density_broken(method) = method isa CosDensityMethod && VERSION < v"1.11"
enzyme_toll(method, toll) = enzyme_cos_density_broken(method) && !(toll isa Broken) ? Broken(toll) : toll
@testset "Enzyme" begin
    args = bs_args()
    @test !isnothing(Base.get_extension(FinancialFFT, :FinancialFFTEnzymeCoreExt))
    for case in METHOD_CASES, (kind, toll) in case.payoffs, iscall in (true, false)
        price = enzyme_bs_pricer(case.method, Val(kind), iscall)
        g = analytic_bs_pricer(kind, iscall)
        reference = ForwardDiff.gradient(x -> g(x...), args)
        @testset "$(case.name) $kind $(iscall ? "call" : "put") $mode_name" for (mode_name, mode) in ("Forward" => ENZYME_FORWARD, "Reverse" => Enzyme.Reverse)
            test_within(() -> max_abs_diff(collect(only(Enzyme.gradient(mode, Const(price), args))), reference), enzyme_toll(case.method, toll.enzyme))
        end
    end
    # LewisMethod(ε) and CosMethod(ε): the grid comes from quadrature_grid and cos_range_and_terms, inactive for Enzyme (#48)
    @testset "$(nameof(typeof(method)))(ε) $(kind) $mode_name" for method in (LewisMethod(1e-10), CosMethod(1e-10)), kind in (:european, :binary), (mode_name, mode) in ("Forward" => ENZYME_FORWARD, "Reverse" => Enzyme.Reverse)
        price = enzyme_bs_pricer(method, Val(kind), true)
        g = analytic_bs_pricer(kind, true)
        reference = ForwardDiff.gradient(x -> g(x...), args)
        test_within(() -> max_abs_diff(collect(only(Enzyme.gradient(mode, Const(price), args))), reference), 1e-7)
    end
    # CosMethod differentiates its range (#64, D-016): at N = 64 the gradient is that of the price as computed.
    @testset "CosMethod(64), Heston smile, $mode_name (#64)" for (mode_name, mode) in ("Forward" => ENZYME_FORWARD, "Reverse" => Enzyme.Reverse)
        Ks = collect(60.0:10.0:160.0)
        smile = FinancialMonteCarlo.EuropeanOptionSmile(1.0, Ks, Ks .>= 100.0)
        price(x) = sum(pricer(HestonProcess(x[3], x[4], 0.0, x[5], x[6], x[7]), Underlying(x[1], 0.01), ZeroRate(x[2]), CosMethod(64), smile))
        x0 = [100.0, 0.02, 0.3, 0.2, 1.5, -0.7, 0.04]
        @test only(Enzyme.gradient(mode, Const(price), x0)) ≈ ForwardDiff.gradient(price, x0) rtol = 1e-12
    end
    # Float32 Heston (complex sqrt and inv of ComplexF32): wrong without an error until Enzyme 0.13.222
    # (EnzymeAD/Enzyme.jl#4108). Against ForwardDiff in Float32, so within the rounding of Float32.
    @testset "Float32 Heston $(nameof(typeof(method))) $mode_name (Enzyme#4108)" for method in (CosMethod(256), LewisMethod(1.0f-4)), (mode_name, mode) in ("Forward" => ENZYME_FORWARD, "Reverse" => Enzyme.Reverse)
        price32(x) = pricer(HestonProcess(x[1], x[2], zero(x[1]), x[3], x[4], x[5]), Underlying(100.0f0, 0.01f0), ZeroRate(0.02f0), method, EuropeanOption(1.0f0, 100.0f0))
        x0 = Float32[0.3, 0.2, 2.0, -0.5, 0.04]
        @test only(Enzyme.gradient(mode, Const(price32), x0)) ≈ ForwardDiff.gradient(price32, x0) rtol = 1e-3
    end
    # Scores of the densities, at a point and at an array of points, against ForwardDiff.
    y = collect(range(-0.5, 0.5, length = 11))
    @testset "$(nameof(typeof(method))) $task $mode_name" for method in (FFTDensityInverter(), CosDensityMethod()), task in ("f(y)", "density_values"), (mode_name, mode) in ("Forward" => ENZYME_FORWARD, "Reverse" => Enzyme.Reverse)
        merton(s) = MertonProcess(s[1], 5.0, 0.03, 0.02)
        score = task == "f(y)" ? (s -> log(density(merton(s), Underlying(100.0, 0.01), ZeroRate(0.02), method, 1.0)(0.1))) : (s -> sum(log.(FinancialFFT.density_values(density(merton(s), Underlying(100.0, 0.01), ZeroRate(0.02), method, 1.0), y))))
        @test only(Enzyme.gradient(mode, Const(score), [0.2])) ≈ ForwardDiff.gradient(score, [0.2]) rtol = 1e-10 broken = enzyme_cos_density_broken(method)
    end
end
