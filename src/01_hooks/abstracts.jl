using FinancialMonteCarlo
import FinancialMonteCarlo.pricer, FinancialMonteCarlo.AbstractMethod

# The sizing of a method (#167): its size, given as numbers, or a tolerance from which it follows at pricing time. A method keeps it in its field `grid`, and
# its type is the parameter of the supertype: AbstractIntegrationMethod{<:Tolerance} is every method with a tolerance.
abstract type Sizing end
# The given sizes, one type for each kind of numbers: QuadratureGrid, FFTGrid, CosTerms, CosPlannedTerms, DensityGrid.
abstract type FixedSize <: Sizing end
# The tolerance, one type for every method. size_max is in the unit of the size of the method: nodes (LewisMethod), terms (CosMethod) or the power of two of the
# nodes (the methods with an FFT). So is its check, which the constructor of the method gives.
struct Tolerance{num <: Real, num_1 <: Integer, num_2 <: Union{Nothing, Real}} <: Sizing
    ε::num
    size_max::num_1
    # the tolerance of the relative derivatives θ ∂V/∂θ, or nothing for the price alone (#148): only CosMethod reads it
    gradient_tolerance::num_2
    function Tolerance(ε::num, size_max::num_1, gradient_tolerance::num_2 = nothing, check_size = check_nodes) where {num <: Real, num_1 <: Integer, num_2 <: Union{Nothing, Real}}
        check_tolerance(ε, size_max, gradient_tolerance, check_size)
        return new{num, num_1, num_2}(ε, size_max, gradient_tolerance)
    end
end

abstract type AbstractIntegrationMethod{S <: Sizing} <: FinancialMonteCarlo.AbstractMethod end
abstract type AbstractFFTMethod{S <: Sizing} <: AbstractIntegrationMethod{S} end
abstract type AbstractIntegralMethod{S <: Sizing} <: AbstractIntegrationMethod{S} end
Base.broadcastable(x::AbstractIntegrationMethod) = Ref(x)

# Methods that compute a density (density), and price by integrating the payoff against it.
abstract type AbstractDensityMethod{S <: Sizing} <: AbstractIntegralMethod{S} end

# fixed_size(method, model, underlying, zero_rate, payoff): the same method with the size that its tolerance gives for this model and payoff. The one function
# that a method with a tolerance adds to its pricer, which knows given sizes only: pricer and the plans call it. A constant for
# differentiation.
fixed_size(method::AbstractIntegrationMethod{<:FixedSize}, model, und, zero_rate, payoff) = method
ChainRulesCore.@non_differentiable fixed_size(::Any, ::Any, ::Any, ::Any, ::Any)
