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
const cml_tolerances = tolerances(price = 1e-8, dual = 1e-7, taylor = 1e-6, hessian = 5e-6, mooncake_gpu = 1e-7)
const cml_binary_tolerances = tolerances(price = 1e-9, dual = 1e-8, hyper = 1e-7, mooncake_gpu = 1e-8)
const cm_tolerances = tolerances(price = 1e-7, dual = 5e-7, hyper = 5e-6, hessian = 1e-5, mooncake_gpu = 5e-7)
const cm_binary_tolerances = tolerances(price = 1e-8, dual = 1e-7, hyper = 1e-6, mooncake_gpu = 1e-7)
const density_tolerances = tolerances(price = 1e-8, taylor = 1e-7, hessian = 1e-6, mooncake_gpu = 1e-8)
const cos_density_tolerances = tolerances(price = 1e-8, taylor = 1e-7, hessian = 1e-6, mooncake_gpu = 1e-8)

# ControlVariate with a given reference: the default one is the model itself here, and nothing would be left to integrate.
const METHOD_CASES = [(name = "LewisMethod", method = LewisMethod(600.0, 20000), payoffs = Dict(kind => kind == :binary ? lewis_binary_tolerances : lewis_tolerances for kind in PAYOFF_KINDS)), (name = "CosMethod", method = CosMethod(2^12), payoffs = Dict(kind => cos_tolerances for kind in PAYOFF_KINDS)), (name = "ControlVariate", method = ControlVariate(LewisMethod(60.0, 601); reference = BlackScholesProcess(0.25)), payoffs = Dict(kind => lewis_tolerances for kind in PAYOFF_KINDS)), (name = "CarrMadanLewisMethod", method = CarrMadanLewisMethod(600.0, 16), payoffs = Dict(:european => cml_tolerances, :european_smile => cml_tolerances, :binary => cml_binary_tolerances, :binary_smile => cml_binary_tolerances)), (name = "CarrMadanMethod", method = CarrMadanMethod(400.0, 18), payoffs = Dict(:european => cm_tolerances, :european_smile => cm_tolerances, :binary => cm_binary_tolerances, :binary_smile => cm_binary_tolerances)), (name = "FFTDensityInverter", method = FFTDensityInverter(), payoffs = Dict(kind => density_tolerances for kind in PAYOFF_KINDS)), (name = "CosDensityMethod", method = CosDensityMethod(), payoffs = Dict(kind => cos_density_tolerances for kind in PAYOFF_KINDS))]

# Non Black Scholes models, with the parameters used across the package examples.
model_cases() = ["Merton" => MertonProcess(0.2, 5.0, 0.03, 0.02), "Kou" => KouProcess(0.2, 5.0, 0.3, 30.0, 20.0), "VarianceGamma" => VarianceGammaProcess(0.2, 0.03, 0.01), "NormalInverseGaussian" => NormalInverseGaussianProcess(0.2, 0.01, 0.01), "LogNormalMixture" => LogNormalMixture((0.15, 0.3), (0.6,)), "Heston" => HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04)]
