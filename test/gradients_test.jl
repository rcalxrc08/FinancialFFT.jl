# Gradients with respect to (S0, K, r, T, σ, d) against the gradient of blsprice / blsbin.
@testset "Black Scholes gradients vs FinancialToolbox" begin
    args = bs_args()
    for case in METHOD_CASES, (kind, toll) in case.payoffs, iscall in (true, false)
        f = fft_bs_pricer(case.method, kind, iscall)
        g = analytic_bs_pricer(kind, iscall)
        reference = ForwardDiff.gradient(x -> g(x...), args)
        @testset "$(case.name) $kind $(iscall ? "call" : "put")" begin
            @testset "ForwardDiff" begin
                test_within(() -> max_abs_diff(ForwardDiff.gradient(x -> f(x...), args), reference), toll.forwarddiff)
            end
            # Nested duals, which reach the fft of the FFT methods as arrays of duals. The puts are parity.
            iscall && @testset "ForwardDiff Hessian" begin
                test_within(() -> max_abs_diff(ForwardDiff.hessian(x -> f(x...), args), ForwardDiff.hessian(x -> g(x...), args)), toll.hessian)
            end
            @testset "ReverseDiff" begin
                test_within(() -> max_abs_diff(ReverseDiff.gradient(x -> f(x...), args), reference), toll.reversediff)
            end
            @testset "Zygote" begin
                test_within(() -> max_abs_diff([something(x, 0.0) for x in Zygote.gradient(f, args...)], reference), toll.zygote)
            end
            @testset "Mooncake" begin
                test_within(() -> max_abs_diff(mooncake_gradient(x -> f(x...), args), reference), toll.mooncake)
            end
        end
    end
end

# CosMethod differentiates its truncation range (#64, D-016): at a small N, where the series has not converged and the price
# depends on the range, every back-end gives the derivative of the price as computed (with a constant range they were
# 5e-5 off central differences here).
@testset "CosMethod(64), Heston smile: gradients of the price as computed (#64)" begin
    Ks = collect(60.0:10.0:160.0)
    smile = FinancialMonteCarlo.EuropeanOptionSmile(1.0, Ks, Ks .>= 100.0)
    w = collect(1.0:length(Ks))
    # (S0, r, σ, σ₀, κ, ρ, θ)
    price(x) = sum(w .* pricer(HestonProcess(x[3], x[4], 0.0, x[5], x[6], x[7]), Underlying(x[1], 0.01), ZeroRate(x[2]), CosMethod(64), smile))
    x0 = [100.0, 0.02, 0.3, 0.2, 1.5, -0.7, 0.04]
    fd = map(eachindex(x0)) do k
        h = 1e-6 * max(abs(x0[k]), 1e-2)
        e = zeros(length(x0))
        e[k] = h
        (price(x0 + e) - price(x0 - e)) / 2h
    end
    relative(g) = maximum(abs.(g - fd)) / maximum(abs.(fd))
    @test relative(ForwardDiff.gradient(price, x0)) < 1e-6
    @test relative(ReverseDiff.gradient(price, x0)) < 1e-6
    @test relative(only(Zygote.gradient(price, x0))) < 1e-6
    @test relative(mooncake_gradient(price, x0)) < 1e-6
end

# The derivatives of the Heston exponent at a node are written by hand, and every back-end takes its rule from them: in the parameters and the
# maturity against central differences, first and second order, and with some of the parameters constant, which takes the kernel itself.
@testset "Heston in its parameters and the maturity, $(nameof(typeof(method)))" for method in (CosMethod(1e-10), LewisMethod(1e-10), CarrMadanMethod(300.0, 12))
    # (σ, σ₀, κ, ρ, θ, T)
    price(x) = pricer(HestonProcess(x[1], x[2], 0.0, x[3], x[4], x[5]), Underlying(100.0, 0.01), ZeroRate(0.02), method, EuropeanOption(x[6], 105.0))
    x0 = [0.3, 0.2, 1.5, -0.7, 0.04, 0.8]
    # fourth order
    difference(f, k, h) = (e = h .* (eachindex(x0) .== k); (8 .* (f(x0 + e) .- f(x0 - e)) .- (f(x0 + 2e) .- f(x0 - 2e))) ./ 12h)
    steps = 2e-3 .* abs.(x0)
    gradient = ForwardDiff.gradient(price, x0)
    @test gradient ≈ [difference(price, k, steps[k]) for k in eachindex(x0)] rtol = 1e-7
    @test only(Zygote.gradient(price, x0)) ≈ gradient rtol = 1e-10
    @test mooncake_gradient(price, x0) ≈ gradient rtol = 1e-10
    @test ForwardDiff.hessian(price, x0) ≈ reduce(hcat, [difference(x -> ForwardDiff.gradient(price, x), k, steps[k]) for k in eachindex(x0)]) rtol = 1e-6
    # forward over reverse: ForwardDiff's numbers in the rules that Zygote takes, those of the truncation range too
    @test Zygote.hessian(price, x0) ≈ ForwardDiff.hessian(price, x0) rtol = 1e-8
    some = [2, 4]
    constant_parts(y) = pricer(HestonProcess(x0[1], y[1], 0.0, x0[3], y[2], x0[5]), Underlying(100.0, 0.01), ZeroRate(0.02), method, EuropeanOption(x0[6], 105.0))
    @test ForwardDiff.gradient(constant_parts, x0[some]) ≈ gradient[some] rtol = 1e-10
end

# Zygote through the Clenshaw recurrences of the smiles (SerialMode) goes through their reverse rules (#47): against
# ForwardDiff, on smiles of several strikes, vanilla and binary, odd and even N.
@testset "Zygote through the Clenshaw recurrences, $name" for (name, method) in ("LewisMethod" => LewisMethod(600.0, 20000), "LewisMethod, odd N" => LewisMethod(600.0, 20001), "CosMethod" => CosMethod(2^12), "CosDensityMethod" => CosDensityMethod())
    Ks = collect(range(70.0, 140.0, length = 8))
    iscall = [isodd(i) for i in eachindex(Ks)]
    params = [100.0, 0.02, 0.2, 5.0, 0.03, 0.02]
    merton(x) = MertonProcess(x[3], x[4], x[5], x[6])
    # single options too: one strike goes through the scalar Clenshaw sums and their ChainRules rules (clenshaw.jl)
    for smile in (FinancialMonteCarlo.EuropeanOptionSmile(1.0, Ks, iscall), FinancialMonteCarlo.BinaryEuropeanOptionSmile(1.0, Ks, iscall), EuropeanOption(1.0, 105.0), BinaryEuropeanOption(1.0, 95.0, false))
        price = x -> sum(pricer(merton(x), Underlying(x[1], 0.01), ZeroRate(x[2]), method, smile))
        @test max_abs_diff(only(Zygote.gradient(price, params)), ForwardDiff.gradient(price, params)) < 1e-9
    end
end

# Mooncake's reverse rules of the Clenshaw sums (#111), which add into the tangents of the coefficients, against finite
# differences: both forms of the recurrence (the plain one at θ = 0.7, Reinsch's near 0 and near π). Float64 only: near
# θ = 0 the finite differences of Float32 are too noisy (there the Float32 rule matches the Float64 derivative to 4e-6).
import Random
@testset "Mooncake rules of the Clenshaw sums (#111), θ = $θ" for θ in (0.7, 0.05, 3.1)
    rng = Random.Xoshiro(1)
    c_re, c_im = randn(rng, 40), randn(rng, 40)
    for only_real in (Val(true), Val(false))
        Mooncake.TestUtils.test_rule(rng, FinancialFFT.clenshaw_exp_sum, c_re, c_im, θ, only_real; is_primitive = true, mode = Mooncake.ReverseMode)
    end
    Mooncake.TestUtils.test_rule(rng, FinancialFFT.clenshaw_cos_sum, c_re, θ; is_primitive = true, mode = Mooncake.ReverseMode)
end
# The sums of a whole smile, four strikes per loop (#118): both forms in one smile, with and without the phases.
@testset "Mooncake rule of clenshaw_exp_sums (#118), φ = $(typeof(φ))" for φ in ([0.3, -1.1, 0.5, 2.0, 0.0, 1.0], nothing)
    rng = Random.Xoshiro(1)
    c_re, c_im = randn(rng, 40), randn(rng, 40)
    Mooncake.TestUtils.test_rule(rng, FinancialFFT.clenshaw_exp_sums, c_re, c_im, [0.7, 0.05, 3.1, 1.2, 0.02, 2.0], φ; is_primitive = true, mode = Mooncake.ReverseMode)
end
# CosDensity at many points (#123): the batched real series against one point at a time, and its Mooncake rule.
@testset "clenshaw_cos_sums (#123)" begin
    rng = Random.Xoshiro(3)
    c = randn(rng, 129) .* exp.(-(0:128) ./ 40)
    θ = vcat(range(0.0, 0.05, length = 9), range(0.4, 2.7, length = 17), [3.1, 3.13, 0.2, 3.0, 0.01])
    @test FinancialFFT.clenshaw_cos_sums(c, θ) ≈ map(t -> FinancialFFT.clenshaw_cos_sum(c, t), θ) rtol = 1e-13
    Mooncake.TestUtils.test_rule(rng, FinancialFFT.clenshaw_cos_sums, c[1:40], collect(range(0.02, 3.12, length = 19)); is_primitive = true, mode = Mooncake.ReverseMode)
    # Zygote through its ChainRules rule, against ForwardDiff (one point at a time on dual numbers).
    loss = x -> sum(abs2, FinancialFFT.clenshaw_cos_sums(x[1:129], x[130:end]))
    x0 = vcat(c, θ)
    @test only(Zygote.gradient(loss, x0)) ≈ ForwardDiff.gradient(loss, x0) rtol = 1e-12
end
# The same sums as one strike at a time, whatever the mix of forms and the number of strikes: bit for bit on Julia 1.13
# locally, within rounding on the 1.11 CI (the compiler fuses the muladds of the lanes differently).
@testset "clenshaw_exp_sums against one strike at a time (#118)" begin
    rng = Random.Xoshiro(2)
    c_re, c_im = randn(rng, 300) .* exp.(-(0:299) ./ 60), randn(rng, 300) .* exp.(-(0:299) ./ 60)
    θ = vcat(range(0.0, 0.05, length = 7), range(0.4, 2.7, length = 9), [3.1, 3.13, 0.2, 3.0, 0.01])
    S = map(t -> FinancialFFT.clenshaw_exp_sum(c_re, c_im, t), θ)
    @test FinancialFFT.clenshaw_exp_sums(c_re, c_im, θ, nothing) ≈ first.(S) rtol = 1e-13
    φ = collect(range(-1.0, 1.0, length = length(θ)))
    for L in (1, 2, 8, 16)
        @test all(FinancialFFT.clenshaw_exp_sums_parts(c_re, c_im, θ, Val(L)) .≈ FinancialFFT.clenshaw_exp_sums_parts(c_re, c_im, θ, Val(4)))
    end
    @test FinancialFFT.clenshaw_exp_sums(c_re, c_im, θ, φ) ≈ map((p, s) -> ((sn, co) = sincos(p); co * s[1] - sn * s[2]), φ, S) rtol = 1e-13
end
# Duals in the coefficients and the points (#128): the θ partials as one more coefficient partial, against the recurrence
# on duals one strike at a time, at every width, plain and Reinsch forms.
@testset "clenshaw_exp_sums_parts of duals (#128), $N partials" for N in 1:4
    rng = Random.Xoshiro(3)
    dual(x) = ForwardDiff.Dual{Nothing}(x, ntuple(_ -> randn(rng), N))
    c_re, c_im = dual.(randn(rng, 200) .* exp.(-(0:199) ./ 40)), dual.(randn(rng, 200) .* exp.(-(0:199) ./ 40))
    θ = dual.(vcat(range(0.0, 0.05, length = 5), range(0.4, 2.7, length = 7), [3.1, 3.13]))
    S = map(t -> FinancialFFT.clenshaw_exp_sum(c_re, c_im, t), θ)
    S_re, S_im = FinancialFFT.clenshaw_exp_sums_parts(c_re, c_im, θ)
    for (a, b) in ((S_re, first.(S)), (S_im, last.(S)))
        @test ForwardDiff.value.(a) ≈ ForwardDiff.value.(b) rtol = 1e-13
        @test reduce(vcat, collect.(ForwardDiff.partials.(a))) ≈ reduce(vcat, collect.(ForwardDiff.partials.(b))) rtol = 1e-12
    end
end
