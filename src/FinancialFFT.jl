module FinancialFFT
import FFTA
using FFTW, PatternVectors, MuladdMacro, ChainRulesCore, FinancialMonteCarlo, Adapt
import FinancialMonteCarlo: BinaryEuropeanOptionSmile, EuropeanOptionSmile
using IrrationalConstants: twoπ, invπ
using FinancialClosedForms: AnalyticMethod
using FinancialToolbox: blsbin, BranchFreeMath
using Accessors: @set
using FinancialToolbox.PrimalValues: innermost_value
using LinearAlgebra: dot
include("01_hooks/abstracts.jl")
include("01_hooks/mods.jl")
include("01_hooks/checks.jl")
include("02_range/extrema_computation_opt.jl")
include("03_utils/types.jl")
include("03_utils/fft.jl")
include("03_utils/clenshaw.jl")
include("03_utils/clenshaw_smile.jl")
include("03_utils/phased_cos_sum.jl")
include("03_utils/cos_payoff_sums.jl")
include("03_utils/gridding.jl")
include("03_utils/payoffs.jl")
include("04_charexp/charexp.jl")
include("05_methods/carrmadan.jl")
include("05_methods/carrmadan_lewis.jl")
include("05_methods/fft_parameters.jl")
include("05_methods/lewis.jl")
include("05_methods/cos.jl")
include("05_methods/control_variate.jl")
include("05_methods/plans.jl")
include("05_methods/surface_batch.jl")
include("06_densities/density.jl")
include("06_densities/utils_density.jl")
include("06_densities/cos_density.jl")
include("06_densities/fft_density.jl")
include("01_hooks/constants.jl") # last: it names functions of every stage

export pricer

end # module
