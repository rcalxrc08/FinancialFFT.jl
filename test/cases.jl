# Capabilities and tolerances of each method against the Black Scholes closed formulas.
# `Broken(...)` marks combinations that run but are known to fail: see the manual, "Automatic differentiation".

# `dual` is either one tolerance or a NamedTuple with one tolerance per Black Scholes input (see BS_ARG_NAMES).
# `mooncake_gpu` is Broken by default, so that a new method reports when it starts working. Every method has a tolerance:
# Lewis, COS and CosDensityMethod since Mooncake 0.5.72 (chalk-lab/Mooncake.jl#1450, checked 2026-11-22); the Carr-Madan
# methods and FFTDensityInverter since #63 (2026-12-03, Mooncake 0.5.74, CUDA 6.5.1): the fft rules accept CuArrays,
# the stencils are zero-derivative primitives, the density calls the vectorised exponent and gathers with a vector.
tolerances(; price, dual = price, hyper = dual, taylor = hyper, taylorn = taylor, forwarddiff = dual, hessian = taylor, reversediff = dual, zygote = dual, mooncake = dual, mooncake_gpu = Broken(mooncake), enzyme = mooncake) = (; price, dual, hyper, taylor, taylorn, forwarddiff, hessian, reversediff, zygote, mooncake, mooncake_gpu, enzyme)
dual_tolerance(toll, name) = toll isa NamedTuple ? toll[name] : toll

# The TaylorSeries checks and the ForwardDiff Hessian include second derivatives, hence their looser tolerances.
const lewis_tolerances = tolerances(price = 1e-10, taylor = 1e-9, mooncake_gpu = 1e-10)
const lewis_binary_tolerances = tolerances(price = 1e-10, taylor = 1e-9, mooncake_gpu = 1e-10)
const cos_tolerances = tolerances(price = 1e-10, taylor = 1e-9, reversediff = 1e-9, zygote = 1e-9, mooncake_gpu = 1e-10)
# the FFT methods are exact at the strikes (#165): 1e-7 to 1e-5 with the interpolation of before, on 64 to 256 times the nodes
const fft_tolerances = tolerances(price = 1e-10, taylor = 1e-9, mooncake_gpu = 1e-10)
const density_tolerances = tolerances(price = 1e-8, taylor = 1e-7, hessian = 1e-6, mooncake_gpu = 1e-8)
const cos_density_tolerances = tolerances(price = 1e-8, taylor = 1e-7, hessian = 1e-6, mooncake_gpu = 1e-8)

# ControlVariate with a given reference: the default one is the model itself here, and nothing would be left to integrate.
const METHOD_CASES = [(name = "LewisMethod", method = LewisMethod(600.0, 20000), payoffs = Dict(kind => kind == :binary ? lewis_binary_tolerances : lewis_tolerances for kind in PAYOFF_KINDS)), (name = "CosMethod", method = CosMethod(2^12), payoffs = Dict(kind => cos_tolerances for kind in PAYOFF_KINDS)), (name = "ControlVariate", method = ControlVariate(LewisMethod(60.0, 601); reference = BlackScholesProcess(0.25)), payoffs = Dict(kind => lewis_tolerances for kind in PAYOFF_KINDS)), (name = "CarrMadanLewisMethod", method = CarrMadanLewisMethod(60.0, 10), payoffs = Dict(kind => fft_tolerances for kind in PAYOFF_KINDS)), (name = "CarrMadanMethod", method = CarrMadanMethod(60.0, 10), payoffs = Dict(kind => fft_tolerances for kind in PAYOFF_KINDS)), (name = "FFTDensityInverter", method = FFTDensityInverter(), payoffs = Dict(kind => density_tolerances for kind in PAYOFF_KINDS)), (name = "CosDensityMethod", method = CosDensityMethod(), payoffs = Dict(kind => cos_density_tolerances for kind in PAYOFF_KINDS))]

# Non Black Scholes models, with the parameters used across the package examples.
model_cases() = ["Merton" => MertonProcess(0.2, 5.0, 0.03, 0.02), "Kou" => KouProcess(0.2, 5.0, 0.3, 30.0, 20.0), "VarianceGamma" => VarianceGammaProcess(0.2, 0.03, 0.01), "NormalInverseGaussian" => NormalInverseGaussianProcess(0.2, 0.01, 0.01), "LogNormalMixture" => LogNormalMixture((0.15, 0.3), (0.6,)), "Heston" => HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04)]

# The same models as functions of their parameters, for the derivatives in each of them, and a point where no parameter is small.
const PARAMETRIC_MODELS = [
    (name = "Black Scholes", build = x -> BlackScholesProcess(x[1]), x0 = [0.2]),
    (name = "Merton", build = x -> MertonProcess(x[1], x[2], x[3], x[4]), x0 = [0.15, 0.6, -0.1, 0.2]),
    (name = "Kou", build = x -> KouProcess(x[1], x[2], x[3], x[4], x[5]), x0 = [0.15, 0.6, 0.4, 8.0, 6.0]),
    (name = "Variance Gamma", build = x -> VarianceGammaProcess(x[1], x[2], x[3]), x0 = [0.2, -0.1, 0.3]),
    (name = "NIG", build = x -> NormalInverseGaussianProcess(x[1], x[2], x[3]), x0 = [0.2, -0.1, 0.3]),
    (name = "LogNormalMixture", build = x -> LogNormalMixture((x[1], x[2]), (x[3],)), x0 = [0.15, 0.3, 0.6]),
    (name = "Heston", build = x -> HestonProcess(x[1], x[2], zero(x[1]), x[3], x[4], x[5]), x0 = [0.3, 0.2, 1.5, -0.7, 0.04]),
]
