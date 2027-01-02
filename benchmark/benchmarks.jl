# The benchmark suite, `SUITE`, which AirspeedVelocity.jl compares with master on every pull request (Benchmark.yml). A row for each path of the package:
# how a row is chosen is in benchmark/CONTEXT.md.
#   Models / model / method, number type          a smile of 13 strikes: every exponent, in the sums of COS and in those of a quadrature
#   Methods / method / option or smile            what each method costs around the exponent, on Black-Scholes
#   Gradients / method or model / back-end        in every parameter of the model, the spot and the rate
#   Other numbers                                 the prices of Heston in the number types of the back-ends that have no row above
#   Plans / model / method / task                 nine smiles by pricer, and on a plan kept for the maturities and the parameters
#   Densities, Chernoff range                     their setup and their values
# In one process the whole suite needs about 7 GB, since the code compiled for the gradients (Zygote, Mooncake) is never freed.
# It uses the public names but for two (density_values, compute_chernorff_limits), and runs on any version since 0.11.
using BenchmarkTools, FinancialFFT, FinancialMonteCarlo, DualNumbers, Enzyme, ForwardDiff, HyperDualNumbers, TaylorSeries, Zygote, Mooncake
# half a second per benchmark, set before the suite is built: each benchmark copies the parameters when it is created
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.5

const SUITE = BenchmarkGroup()

# The models, from a vector of their parameters, those of a calibration
const MODELS = (
    BlackScholes = (x -> BlackScholesProcess(x[1]), [0.2]),
    Merton = (x -> MertonProcess(x[1], x[2], x[3], x[4]), [0.2, 5.0, 0.03, 0.02]),
    Kou = (x -> KouProcess(x[1], x[2], x[3], x[4], x[5]), [0.2, 5.0, 0.3, 30.0, 20.0]),
    VarianceGamma = (x -> VarianceGammaProcess(x[1], x[2], x[3]), [0.2, 0.03, 0.01]),
    NormalInverseGaussian = (x -> NormalInverseGaussianProcess(x[1], x[2], x[3]), [0.2, 0.01, 0.01]),
    Heston = (x -> HestonProcess(x[1], x[2], zero(x[1]), x[3], x[4], x[5]), [0.3, 0.2, 1.5, -0.7, 0.04])
)
const S0, r, d = 100.0, 0.02, 0.01
smile(F, T, strikes) = FinancialMonteCarlo.EuropeanOptionSmile(F(T), collect(F, strikes), collect(strikes) .>= S0)
# the sum of the prices, in the parameters of the model, the spot and the rate
function total_price(model_of, method, payoff)
    price(x) = sum(pricer(model_of(x), Underlying(x[end-1], oftype(payoff.T, d)), ZeroRate(x[end]), method, payoff))
    return price
end

# Every exponent in both types. COS takes its range and its terms from the tolerance at each price, as a calibration without a plan does
for (name, (model_of, x)) in pairs(MODELS), (method_name, method_of) in ("CosMethod(1e-6)" => F -> CosMethod(F(1e-6)), "LewisMethod" => F -> LewisMethod(F(200), 2001)), F in (Float64, Float32)
    SUITE["Models"][string(name)]["$method_name, $F"] = @benchmarkable pricer($(model_of(F.(x))), $(Underlying(F(S0), F(d))), $(ZeroRate(F(r))), $(method_of(F)), $(smile(F, 1, 70:5:130)))
end

# The methods, with Npow at most 14: at 18 a price allocated 22 MB, and the garbage collector moved the median by 20% on the same code (#162)
const METHODS = ["LewisMethod" => LewisMethod(600.0, 20000), "CosMethod" => CosMethod(2^12), "CarrMadanLewisMethod" => CarrMadanLewisMethod(600.0, 14), "CarrMadanMethod" => CarrMadanMethod(400.0, 14), "CosDensityMethod" => CosDensityMethod(), "CarrMadanMethod(1e-6)" => CarrMadanMethod(1e-6)]
const PAYOFFS = ["option" => EuropeanOption(1.0, 105.0), "smile of 101" => smile(Float64, 1, 60:160)]
for (method_name, method) in METHODS, (payoff_name, payoff) in PAYOFFS
    SUITE["Methods"][method_name][payoff_name] = @benchmarkable pricer($(BlackScholesProcess(0.2)), $(Underlying(S0, d)), $(ZeroRate(r)), $method, $payoff)
end

# The gradients: of a smile with every method on Black-Scholes, where the exponent costs least, and of every model with the method of a calibration
function add_gradients!(group, price, x; enzyme = false)
    group["ForwardDiff"] = @benchmarkable ForwardDiff.gradient($price, $x)
    group["Zygote"] = @benchmarkable Zygote.gradient($price, $x)
    group["Mooncake"] = @benchmarkable Mooncake.value_and_gradient!!($(Mooncake.prepare_gradient_cache(price, x)), $price, $x)
    enzyme && (group["Enzyme, reverse"] = @benchmarkable Enzyme.gradient(Enzyme.Reverse, $(Enzyme.Const(price)), $x))
    return group
end
for (method_name, method) in METHODS
    method_name == "CarrMadanMethod(1e-6)" && continue
    (model_of, x) = MODELS.BlackScholes
    add_gradients!(SUITE["Gradients"][method_name], total_price(model_of, method, last(PAYOFFS[2])), [x; S0; r])
end
for (name, (model_of, x)) in pairs(MODELS)
    add_gradients!(SUITE["Gradients"][string(name)], total_price(model_of, CosMethod(1e-6), smile(Float64, 1, 70:5:130)), [x; S0; r]; enzyme = name == :Heston)
end
let (model_of, x) = MODELS.Heston, price = total_price(model_of, CosMethod(1e-6; gradient_tolerance = 1e-6), smile(Float64, 1, 70:5:130))
    SUITE["Gradients"]["Heston, gradient_tolerance"]["ForwardDiff"] = @benchmarkable ForwardDiff.gradient($price, $([x; S0; r]))
end

# One price in the numbers of the other back-ends: a derivative in one parameter, a second derivative, the gradient and the Hessian in all of them
let (model_of, x) = MODELS.Heston, price = total_price(model_of, CosMethod(1e-6), smile(Float64, 1, 70:5:130)), x = [x; S0; r]
    only_first(number) = [number; x[2:end]]
    # TaylorSeries 0.23 renamed set_variables to variables!
    variables = (isdefined(TaylorSeries, :variables!) ? TaylorSeries.variables! : TaylorSeries.set_variables)("x"; numvars = length(x), order = 2)
    for (name, numbers) in ("DualNumbers" => only_first(Dual(x[1], 1.0)), "HyperDualNumbers" => only_first(Hyper(x[1], 1.0, 1.0, 0.0)), "TaylorN, order 2" => x .+ variables)
        SUITE["Other numbers"][name] = @benchmarkable $price($numbers)
    end
end

# What an evaluation of a calibration loss does, a new model under the same smiles
const SURFACE = let maturities = [0.08, 0.16, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], one = smile(Float64, 1, 70:5:130)
    FinancialMonteCarlo.EuropeanOptionSurface(maturities, [one.K for _ in maturities], [one.isCall for _ in maturities])
end
for name in (:Kou, :Heston), (method_name, method) in ("LewisMethod(400, 8001)" => LewisMethod(400.0, 8001), "CarrMadanMethod(400, 12)" => CarrMadanMethod(400.0, 12), "CosMethod(1e-6)" => CosMethod(1e-6))
    (model_of, x) = MODELS[name]
    plan = init(method, model_of(x), Underlying(S0, d), ZeroRate(r))
    by_pricer(x) = sum(pricer(model_of(x), Underlying(S0, d), ZeroRate(r), method, SURFACE))
    on_plan(x) = sum(solve(with_model(plan, model_of(x)), SURFACE))
    SUITE["Plans"][string(name)][method_name]["pricer"] = @benchmarkable $by_pricer($x)
    SUITE["Plans"][string(name)][method_name]["plan"] = @benchmarkable $on_plan($x)
    SUITE["Plans"][string(name)][method_name]["plan, ForwardDiff"] = @benchmarkable ForwardDiff.gradient($on_plan, $x)
end

for (method_name, method) in ("FFTDensityInverter" => FFTDensityInverter(), "CosDensityMethod" => CosDensityMethod())
    model, y = MODELS.Kou[1](MODELS.Kou[2]), collect(range(-1.0, 1.0; length = 1000))
    f = density(model, Underlying(S0, d), ZeroRate(r), method, 1.0)
    SUITE["Densities"][method_name]["setup"] = @benchmarkable density($model, $(Underlying(S0, d)), $(ZeroRate(r)), $method, 1.0)
    SUITE["Densities"][method_name]["1000 points"] = @benchmarkable FinancialFFT.density_values($f, $y)
end

# The truncation range of COS and of the densities: the bounds of each kind of exponent, and their derivatives
range_of(model) = FinancialFFT.compute_chernorff_limits(model, r, d, 1.0)
for name in (:Merton, :Heston)
    (model_of, x) = MODELS[name]
    SUITE["Chernoff range"]["$name"] = @benchmarkable range_of($(model_of(x)))
end
SUITE["Chernoff range"]["Heston, ForwardDiff"] = @benchmarkable range_of($(MODELS.Heston[1]([ForwardDiff.Dual{Nothing}(v, ntuple(j -> float(i == j), 5)...) for (i, v) in enumerate(MODELS.Heston[2])])))
