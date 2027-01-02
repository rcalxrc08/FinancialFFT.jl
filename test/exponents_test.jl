# The characteristic exponent of every model (D-039), through the prices: its values and its derivatives. Enzyme is in enzyme_test.jl.

# The sums over a grid take the branch-free functions of FinancialToolbox in Float32 and Float64, and those of Base in BigFloat (D-039): the same numbers to
# rounding, for a smile with a short maturity, where the frequencies are large, and with a long one.
@testset "$(model.name) against BigFloat, $(nameof(typeof(method))), $T, maturity $maturity" for model in PARAMETRIC_MODELS, method in (CosMethod(128; tail = 1e-12), LewisMethod(150.0, 1001), CarrMadanMethod(150.0, 9)), T in (Float32, Float64), maturity in (0.05, 3.0)
    Ks = [80.0, 95.0, 100.0, 110.0, 130.0]
    prices(::Type{N}) where {N} = pricer(model.build(N.(model.x0)), Underlying(N(100), N(0.01)), ZeroRate(N(0.02)), method, EuropeanOptionSmile(N(maturity), N.(Ks), Ks .>= 100))
    @test eltype(prices(T)) == T
    @test maximum(abs, prices(T) - prices(BigFloat)) < (T == Float32 ? 3e-3 : 1e-11)
end

# The derivatives of the exponents at a node are written by hand, and every back-end takes its rule from them: in the parameters and the
# maturity against central differences, first and second order, and with some of the parameters constant.
@testset "$(model.name) in its parameters and the maturity, $(nameof(typeof(method)))" for model in PARAMETRIC_MODELS, method in (CosMethod(128), LewisMethod(100.0, 1001))
    x0 = [model.x0; 0.8]
    price(x) = pricer(model.build(x), Underlying(100.0, 0.01), ZeroRate(0.02), method, EuropeanOption(x[end], 105.0))
    # fourth order
    difference(f, k, h) = (e = h .* (eachindex(x0) .== k); (8 .* (f(x0 + e) .- f(x0 - e)) .- (f(x0 + 2e) .- f(x0 - 2e))) ./ 12h)
    steps = 2e-3 .* abs.(x0)
    gradient, hessian = ForwardDiff.gradient(price, x0), ForwardDiff.hessian(price, x0)
    @test gradient ≈ [difference(price, k, steps[k]) for k in eachindex(x0)] rtol = 1e-7
    @test only(Zygote.gradient(price, x0)) ≈ gradient rtol = 1e-10
    @test mooncake_gradient(price, x0) ≈ gradient rtol = 1e-10
    @test ReverseDiff.gradient(price, x0) ≈ gradient rtol = 1e-10
    @test hessian ≈ reduce(hcat, [difference(x -> ForwardDiff.gradient(price, x), k, steps[k]) for k in eachindex(x0)]) rtol = 1e-6
    # forward over reverse: ForwardDiff's numbers in the rules that Zygote takes, those of the truncation range too
    @test Zygote.hessian(price, x0) ≈ hessian rtol = 1e-8
    # the first parameter constant
    partly_constant(y) = price([x0[1]; y])
    @test ForwardDiff.gradient(partly_constant, x0[2:end]) ≈ gradient[2:end] rtol = 1e-10
end
