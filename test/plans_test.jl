# The pricing plans of FinancialMonteCarlo (init, solve, with_model, with_market, widen!; FinancialMonteCarlo.jl#94) with the
# methods of this package: the prices and derivatives of pricer, whatever the plan keeps.
using Enzyme: Enzyme

# A Lévy model of a user, Black-Scholes by its variance: with the supertype, the exponent for a unit of time is all it needs
struct VarianceProcess{num <: Number} <: FinancialMonteCarlo.LevyProcess
    v::num
end
FinancialFFT.characteristic_exponent_i(imv, model::VarianceProcess) = imv * imv * (model.v / 2)

# A method of a user with a tolerance (#167): the supertype, whose parameter is the sizing, and the function that gives the size. In no list of the package. It
# counts its choices: a method that takes the default plan gives the same prices, and chooses a size at every one.
struct UserMethod{S <: FinancialFFT.Sizing, M <: FinancialMonteCarlo.AbstractMode} <: FinancialFFT.AbstractIntegralMethod{S}
    grid::S
    mode::M
end
UserMethod(ε) = UserMethod(FinancialFFT.Tolerance(ε, 2^20 + 1), FinancialMonteCarlo.SerialMode())
const USER_CHOICES = Threads.Atomic{Int}(0)
function FinancialFFT.fixed_size(method::UserMethod{<:FinancialFFT.Tolerance}, model, und, zero_rate, payoff)
    Threads.atomic_add!(USER_CHOICES, 1)
    return UserMethod(FinancialFFT.fixed_size(LewisMethod(method.grid.ε), model, und, zero_rate, payoff).grid, method.mode)
end
FinancialMonteCarlo.pricer(model::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve, method::UserMethod{<:FinancialFFT.QuadratureGrid}, payoff::FinancialFFT.FourierPayoff) = pricer(model, und, zero_rate, LewisMethod(method.grid, method.mode), payoff)

@testset "Plans" begin
    und, zero_rate = Underlying(100.0, 0.01), ZeroRate(0.02)
    Ks, iscall = [80.0, 95.0, 100.0, 120.0], [false, false, true, true]
    vanilla(T) = FinancialMonteCarlo.EuropeanOptionSmile(T, Ks, iscall)
    binary(T) = FinancialMonteCarlo.BinaryEuropeanOptionSmile(T, Ks, iscall)
    surface = FinancialMonteCarlo.EuropeanOptionSurface([0.25, 1.0], [Ks, Ks[2:3]], [iscall, iscall[2:3]])
    # the prices of the surface without a plan, one smile after the other
    smile_by_smile(model, und, zero_rate, method) = reduce(vcat, [pricer(model, und, zero_rate, method, smile) for smile in FinancialMonteCarlo.smiles(surface)])
    models = ["BlackScholes" => BlackScholesProcess(0.2), model_cases()...]
    grids = (LewisMethod(400.0, 2001), LewisMethod(400.0, 2000), CarrMadanMethod(400.0, 13), CarrMadanLewisMethod(400.0, 11), CosMethod(256))
    tolerances_ = (LewisMethod(1e-6), CosMethod(1e-6), CarrMadanMethod(1e-4), CarrMadanLewisMethod(1e-4), ControlVariate(LewisMethod(1e-6)), ControlVariate(CarrMadanMethod(1e-4)))
    densities = (CosDensityMethod(), FFTDensityInverter())
    name(method::ControlVariate) = "ControlVariate $(name(method.method))"
    name(method) = "$(nameof(typeof(method))) $(hasproperty(method, :grid) ? nameof(typeof(method.grid)) : "")"

    @testset "prices, $(name(method)), $model_name" for method in (grids..., tolerances_..., densities...), (model_name, model) in models
        plan = @inferred init(method, model, und, zero_rate)
        for payoff in (EuropeanOption(1.0, 105.0), BinaryEuropeanOption(0.5, 105.0, false), vanilla(0.25), binary(2.0), surface)
            @test @inferred(solve(plan, payoff)) == pricer(model, und, zero_rate, method, payoff)
            # again, on the sizes and the transforms kept by the first price
            @test solve(plan, payoff) == pricer(model, und, zero_rate, method, payoff)
        end
        # payoffs of any maturities
        options = [EuropeanOption(T, 105.0) for T in (0.25, 1.0)]
        @test solve.(plan, options) == pricer.(model, und, zero_rate, method, options)
    end

    @testset "a model of a user, $(name(method))" for method in (grids..., tolerances_...)
        model = VarianceProcess(0.04)
        # the terms for the derivatives need the parameters of the model, and nothing else of it (#173)
        with_gradient = CosMethod(1e-6; gradient_tolerance = 1e-6)
        @test pricer(model, und, zero_rate, with_gradient, EuropeanOption(1.0, 105.0)) ≈ pricer(BlackScholesProcess(0.2), und, zero_rate, with_gradient, EuropeanOption(1.0, 105.0)) rtol = 1e-10
        @test pricer(model, und, zero_rate, method, surface) ≈ smile_by_smile(model, und, zero_rate, method) rtol = 1e-12
        @test reduce(vcat, pricer(model, und, zero_rate, method, surface)) ≈ reduce(vcat, pricer(BlackScholesProcess(0.2), und, zero_rate, method, surface)) rtol = 1e-9
        # in its variance: the vega over 2σ
        price(v) = pricer(VarianceProcess(v), und, zero_rate, method, EuropeanOption(1.0, 105.0))
        vega = ForwardDiff.derivative(σ -> pricer(BlackScholesProcess(σ), und, zero_rate, method, EuropeanOption(1.0, 105.0)), 0.2)
        @test ForwardDiff.derivative(price, 0.04) ≈ vega / 0.4 rtol = 1e-6
        @test only(Zygote.gradient(price, 0.04)) ≈ vega / 0.4 rtol = 1e-6
    end

    @testset "another model and another market, $(name(method))" for method in grids
        for (_, model) in models, (_, other) in models[[4, 6]]
            # from any model to a Lévy one (whose exponent is shared by the maturities) and to Heston (whose is not)
            plan = init(method, model, und, zero_rate)
            @test solve(with_model(plan, other), surface) == smile_by_smile(other, und, zero_rate, method)
            @test plan.model === model
        end
        plan = init(method, last(models[4]), und, zero_rate)
        rates = ZeroRate(FinancialMonteCarlo.RateCurve([0.01, 0.03], 2.0))
        @test solve(with_market(plan, Underlying(90.0), rates), surface) == smile_by_smile(plan.model, Underlying(90.0), rates, method)
    end

    # Heston: a plan keeps the part of the exponent that the maturities share (D-028), at a week, where exp(-γT) has not decayed at
    # most nodes, and at 30 years, where it has; with the damping of Carr-Madan given, or capped by the moments from some maturity on.
    @testset "Heston, $(name(method)), $model_name" for method in (grids[1:4]..., CarrMadanMethod(400.0, 13, 3.0)), (model_name, model) in ("no moment explosion" => HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04), "capped damping" => HestonProcess(0.9, 0.3, 0.0, 0.5, 0.3, 0.09))
        plan = init(method, model, und, zero_rate)
        for T in (1 / 52, 0.5, 30.0), payoff in (vanilla(T), binary(T))
            @test @inferred(solve(plan, payoff)) == pricer(model, und, zero_rate, method, payoff)
        end
    end
    # against BigFloat, where exp(-γT) is dropped at other nodes
    @testset "Heston in BigFloat, T = $T" for T in (0.02, 0.5, 5.0)
        price(FT) = pricer(HestonProcess(FT.((0.3, 0.2, 0.0, 1.5, -0.7, 0.04))...), Underlying(FT(100), FT(0.01)), ZeroRate(FT(0.02)), LewisMethod(FT(400), 2001), EuropeanOption(FT(T), FT(105)))
        @test price(Float64) ≈ price(BigFloat) atol = 1e-12
    end

    # FFTW has no plan of a BigFloat: a plan keeps the length of the transform alone, and FFTA computes it
    @testset "Carr-Madan in BigFloat, $(nameof(typeof(method)))" for method in (CarrMadanMethod(400.0, 12), CarrMadanLewisMethod(400.0, 12))
        prices(FT) = solve(init(method, MertonProcess(FT(0.2), FT(0.6), FT(-0.1), FT(0.2)), Underlying(FT(100), FT(0.01)), ZeroRate(FT(0.02))), FinancialMonteCarlo.EuropeanOptionSmile(FT(1), FT.(Ks), iscall))
        @test eltype(prices(BigFloat)) == BigFloat
        @test maximum(abs, prices(BigFloat) - prices(Float64)) < 1e-11
    end

    # CosMethod(ε): the searches of the range start from the optima kept with the sizes (D-028). The prices are those of the same
    # sizes with the whole search, for a model near the first one and for one far from it.
    @testset "kept range of CosMethod, $model_name, $FT" for (model_name, model) in models, FT in (Float64, Float32)
        market, rate, method = Underlying(FT(100), FT(0.01)), ZeroRate(FT(0.02)), CosMethod(FT == Float32 ? 1.0f-2 : 1e-6)
        # every parameter moved by x, up and down in turn
        parameters = FinancialMonteCarlo.parameter_vector(FinancialMonteCarlo.get_parameters(model))
        moved(x) = FinancialMonteCarlo.with_parameters(model, FT.(parameters .* (1 .+ x .* (-1) .^ eachindex(parameters))))
        plan = init(method, moved(0), market, rate)
        for T in FT.((0.02, 0.5, 3.0))
            smile = FinancialMonteCarlo.EuropeanOptionSmile(T, FT.(Ks), iscall)
            @test solve(plan, smile) == pricer(moved(0), market, rate, method, smile)
            fixed = FinancialFFT.cos_fixed_method(method, moved(0), market, rate, smile)
            # In Float32 the rounding of the exponent decides: the ranges differ by an ulp or two, and one ulp in the logarithm of Variance Gamma is
            # multiplied by T / κ, about 400 here (every price moves by 5e-4, their norm by 1e-3; in Float64 by 1e-8, #174).
            ulps = FT == Float32 ? 128 : 16
            for x in (0.01, -0.01, 0.1, -0.1, 0.3, -0.3)
                @test @inferred(solve(with_model(plan, moved(x)), smile)) ≈ pricer(moved(x), market, rate, fixed, smile) atol = ulps * eps(FT) * 100
            end
        end
    end

    # The search stops at s = 1, above the optimum of a large volatility at a long maturity: from a kept optimum it stops there too.
    @testset "kept range of CosMethod, optimum below the search" begin
        method, smile = CosMethod(1e-6), vanilla(30.0)
        plan = init(method, BlackScholesProcess(1.0), und, zero_rate)
        solve(plan, smile)
        fixed = FinancialFFT.cos_fixed_method(method, BlackScholesProcess(1.0), und, zero_rate, smile)
        @test solve(with_model(plan, BlackScholesProcess(1.3)), smile) == pricer(BlackScholesProcess(1.3), und, zero_rate, fixed, smile)
    end

    # the sizes chosen from a tolerance: at the first price of a payoff, kept for other models, larger where asked
    @testset "sizes, $(name(method))" for (method, ε) in zip(tolerances_, (1e-6, 1e-6, 1e-4, 1e-4, 1e-6, 1e-4))
        error(model, prices) = maximum(abs.(prices .- pricer(model, und, zero_rate, LewisMethod(2000.0, 40001), vanilla(1.0))))
        # a near Gaussian law, then a peaked one, whose characteristic function decays slowly in units of its range: every
        # method needs more nodes. Not Black–Scholes: COS takes the same terms whatever the volatility (#155).
        wide, narrow = HestonProcess(0.1, 0.4, 0.0, 1.5, -0.5, 0.16), HestonProcess(0.5, 0.1, 0.0, 1.5, -0.7, 0.01)
        plan = init(method, wide, und, zero_rate)
        smile = vanilla(1.0)
        @test !FinancialMonteCarlo.widen!(plan, smile) # chosen here, nothing to replace
        @test error(wide, solve(plan, smile)) < ε
        moved = with_model(plan, narrow)
        before = solve(moved, smile)
        @test before != pricer(narrow, und, zero_rate, method, smile) # the size of the first model
        @test @inferred(FinancialMonteCarlo.widen!(moved, smile))
        @test error(narrow, solve(moved, smile)) < ε
        # the first plan shares the larger size, which meets its tolerance too
        @test !FinancialMonteCarlo.widen!(moved, smile) && !FinancialMonteCarlo.widen!(plan, smile)
        @test error(wide, solve(plan, smile)) < ε
        # a surface: every maturity has its own size
        @test FinancialMonteCarlo.widen!(moved, surface) isa Bool
        @test solve(moved, surface) isa Vector{Float64}
        # one plan priced by several threads
        smiles = [vanilla(T) for T in range(0.1, 2.0, length = 16)]
        threaded = Vector{Vector{Float64}}(undef, length(smiles))
        shared = init(method, wide, und, zero_rate)
        Threads.@threads for i in eachindex(smiles)
            threaded[i] = solve(shared, smiles[i])
        end
        @test threaded == [pricer(wide, und, zero_rate, method, smile) for smile in smiles]
    end

    # The reason for the sizing in the supertype (#167): the plan of a method that the package does not know keeps its sizes.
    @testset "a method of a user with a tolerance" begin
        method, lewis = UserMethod(1e-6), LewisMethod(1e-6)
        first_model, other = last(models[2]), last(models[6])
        choices(f) = (before = USER_CHOICES[]; f(); USER_CHOICES[] - before)
        plan = @inferred init(method, first_model, und, zero_rate)
        for payoff in (EuropeanOption(1.0, 105.0), BinaryEuropeanOption(0.5, 105.0, false), vanilla(0.25), binary(2.0), surface)
            @test pricer(first_model, und, zero_rate, method, payoff) == pricer(first_model, und, zero_rate, lewis, payoff)
            @test @inferred(solve(plan, payoff)) == pricer(first_model, und, zero_rate, lewis, payoff)
            # chosen by the first price and kept, for another model too
            @test choices(() -> (solve(plan, payoff); solve(with_model(plan, other), payoff))) == 0
        end
        # the sizes grow as those of LewisMethod
        lewis_plan = init(lewis, first_model, und, zero_rate)
        solve(lewis_plan, vanilla(0.25))
        for model in (other, first_model)
            moved, lewis_moved = with_model(plan, model), with_model(lewis_plan, model)
            @test FinancialMonteCarlo.widen!(moved, vanilla(0.25)) == FinancialMonteCarlo.widen!(lewis_moved, vanilla(0.25))
            @test solve(moved, vanilla(0.25)) == solve(lewis_moved, vanilla(0.25))
        end
        # the choice is a constant for differentiation, with no mark of the user
        price(method) = x -> sum(pricer(BlackScholesProcess(x[2]), Underlying(x[1], 0.01), zero_rate, method, vanilla(0.25)))
        reference = ForwardDiff.gradient(price(lewis), [100.0, 0.2])
        for gradient in (ForwardDiff.gradient, (f, x) -> only(Zygote.gradient(f, x)), mooncake_gradient, (f, x) -> only(Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), x)))
            @test maximum(abs, gradient(price(method), [100.0, 0.2]) - reference) < 1e-9
        end
    end

    # A control variate on a method that does not choose its size for a difference: the method keeps its tolerance and sizes every price, at the first model
    # and at the others, and there is nothing to widen.
    @testset "ControlVariate of a method that sizes each price, $(name(method))" for method in (CosMethod(1e-6), CarrMadanLewisMethod(1e-4), UserMethod(1e-6))
        controlled = ControlVariate(method)
        plan = @inferred init(controlled, last(models[2]), und, zero_rate)
        for (_, model) in models[[2, 6]], payoff in (vanilla(0.25), surface)
            moved = with_model(plan, model)
            @test @inferred(solve(moved, payoff)) == pricer(model, und, zero_rate, controlled, payoff)
            @test !FinancialMonteCarlo.widen!(moved, payoff)
        end
    end

    # A plan that grew covers the parameters next to those it grew for: a calibration that ends there does not start again for a rounding (D-032). From the
    # start of a calibration to its optimum on a DAX surface. Not the control variate of Carr-Madan: no margin in an FFT, whose sizes follow the parameters there.
    @testset "sizes next to those of a plan that grew, $(name(method)), $model_name" for (method, ε) in zip(tolerances_[1:5], (1e-6, 1e-6, 1e-4, 1e-4, 1e-6)), (model_name, build, start, optimum) in (("NIG", p -> NormalInverseGaussianProcess(p...), (0.2, -0.03, 0.16), (0.16, -0.316, 0.265)), ("Merton", p -> MertonProcess(p...), (0.2, 0.5, -0.1, 0.2), (0.122, 0.749, -0.18, 0.12)), ("Heston", p -> HestonProcess(p[1], p[2], 0.0, p[3], p[4], p[5]), (0.3, 0.2, 1.0, -0.5, 0.04), (1.14, 0.208, 6.1, -0.692, 0.0522)))
        smiles = vanilla.((0.25, 0.5, 1.0, 3.0))
        plan = init(method, build(start), und, zero_rate)
        foreach(smile -> solve(plan, smile), smiles)
        foreach(smile -> FinancialMonteCarlo.widen!(with_model(plan, build(optimum)), smile), smiles)
        for x in (0.0, 1e-12, -1e-12, 1e-8, -1e-8, 1e-5, -1e-5, 1e-3, -1e-3)
            model = build(optimum .* (1 + x))
            @test !any([FinancialMonteCarlo.widen!(with_model(plan, model), smile) for smile in smiles])
        end
        reference = pricer(build(optimum), und, zero_rate, LewisMethod(2000.0, 40001), smiles[3])
        @test maximum(abs.(solve(with_model(plan, build(optimum)), smiles[3]) .- reference)) < ε
    end

    @testset "float types, $(name(method))" for method in (grids..., LewisMethod(1.0f-2), CosMethod(1.0f-2), CarrMadanMethod(1.0f-1), CarrMadanLewisMethod(1.0f-1), ControlVariate(LewisMethod(1.0f-2)))
        und32, rate32 = Underlying(100.0f0, 0.01f0), ZeroRate(0.02f0)
        smile32 = FinancialMonteCarlo.EuropeanOptionSmile(1.0f0, Float32.(Ks), iscall)
        for model32 in (VarianceGammaProcess(0.2f0, 0.03f0, 0.01f0), HestonProcess(0.3f0, 0.2f0, 0.0f0, 1.5f0, -0.7f0, 0.04f0))
            plan = init(method, model32, und32, rate32)
            @test @inferred(solve(plan, smile32)) isa Vector{Float32}
            @test solve(plan, smile32) == pricer(model32, und32, rate32, method, smile32)
            # a payoff in another type than the plan
            @test solve(plan, vanilla(1.0)) == pricer(model32, und32, rate32, method, vanilla(1.0))
        end
    end

    # The derivatives in the parameters of the model, on a plan built outside of the function, and in the spot too on a plan
    # built inside. The structure is a constant for every back-end; Enzyme needs no runtime activity. One case for each path
    # of plans.jl: a grid with the exponent shared by the maturities (Variance Gamma) or a part of it (Heston), and the sizes of a
    # tolerance, with an FFT or without.
    vg(x) = VarianceGammaProcess(x[1], x[2], x[3])
    heston(x) = HestonProcess(x[1], x[2], 0.0, 1.5, -0.7, x[3])
    @testset "AD, $(name(method)), $build" for (method, build) in ((grids[1], vg), (grids[1], heston), (grids[3], vg), (grids[3], heston), (grids[4], vg), (grids[4], heston), (tolerances_[2], heston), (tolerances_[3], heston), (tolerances_[5], heston))
        x0 = [0.2, 0.03, 0.04]
        first_smile, second_smile = vanilla(0.25), binary(1.0)
        price(x) = sum(pricer(build(x), und, zero_rate, method, first_smile)) + sum(pricer(build(x), und, zero_rate, method, second_smile))
        plan = init(method, build(x0), und, zero_rate)
        function on_plan(x)
            moved = with_model(plan, build(x))
            return sum(solve(moved, first_smile)) + sum(solve(moved, second_smile))
        end
        function from_scratch(x)
            new = init(method, build(x), Underlying(x[4], 0.01), zero_rate)
            return sum(solve(new, first_smile)) + sum(solve(new, second_smile))
        end
        reference = ForwardDiff.gradient(price, x0)
        toll = 1e-9 * maximum(abs, reference)
        unit(i) = Float64.(1:3 .== i)
        @test ForwardDiff.gradient(on_plan, x0) ≈ reference atol = toll
        @test ForwardDiff.gradient(from_scratch, [x0; 100.0])[1:3] ≈ reference atol = toll
        @test ReverseDiff.gradient(on_plan, x0) ≈ reference atol = toll
        @test only(Zygote.gradient(on_plan, x0)) ≈ reference atol = toll
        @test mooncake_gradient(on_plan, x0) ≈ reference atol = toll
        @test Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(on_plan), x0)[1] ≈ reference atol = toll
        @test collect(Enzyme.gradient(Enzyme.Forward, Enzyme.Const(on_plan), x0)[1]) ≈ reference atol = toll
        @test [DualNumbers.epsilon(on_plan(Dual.(x0, unit(i)))) for i = 1:3] ≈ reference atol = toll
        @test [on_plan(Hyper.(x0, unit(i), 0.0, 0.0)).epsilon1 for i = 1:3] ≈ reference atol = toll
        @test [on_plan([Taylor1([x0[j], unit(i)[j]], 2) for j = 1:3])[1] for i = 1:3] ≈ reference atol = toll
    end
    # The second derivatives, and the derivative in the maturity, which the rule of Zygote for Heston has of its own.
    @testset "second derivatives and maturity, $(name(method)), Heston" for method in (grids[1], grids[3], grids[4], tolerances_[2])
        x0 = [0.2, 0.03, 0.04]
        plan = init(method, heston(x0), und, zero_rate)
        smile = vanilla(0.25)
        solve(plan, smile)
        fixed = method === tolerances_[2] ? FinancialFFT.cos_fixed_method(method, heston(x0), und, zero_rate, smile) : method
        reference = ForwardDiff.hessian(x -> sum(pricer(heston(x), und, zero_rate, fixed, smile)), x0)
        @test ForwardDiff.hessian(x -> sum(solve(with_model(plan, heston(x)), smile)), x0) ≈ reference rtol = 1e-7
        method === tolerances_[2] && continue # the sizes of a tolerance are kept by maturity
        price(T) = sum(solve(plan, vanilla(T)))
        @test only(Zygote.gradient(price, 0.25)) ≈ ForwardDiff.derivative(T -> sum(pricer(heston(x0), und, zero_rate, method, vanilla(T))), 0.25) rtol = 1e-9
    end
end
