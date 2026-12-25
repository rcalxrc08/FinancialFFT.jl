# The constants for differentiation (#166): the list of src/01_hooks/constants.jl against the @non_differentiable marks and
# the rules that the extensions define from it. A function marked and not listed is a constant for Zygote alone: Enzyme and
# Mooncake would differentiate it, or give a wrong derivative without an error.
using Enzyme: EnzymeRules

@testset "Constants for differentiation" begin
    constants = FinancialFFT.CONSTANTS
    @test allunique(constants)
    @testset "exceptions of $name" for (name, exceptions) in ("ChainRules" => FinancialFFT.NOT_CHAINRULES, "Enzyme" => FinancialFFT.NOT_ENZYME, "Mooncake" => FinancialFFT.NOT_MOONCAKE)
        @test isempty(setdiff(exceptions, constants))
    end
    # The function of a rule, from the type at the given position of its signature.
    rule_function(method, position) = Base.unwrap_unionall(method.sig).parameters[position].instance
    # @non_differentiable defines an frule, which the package writes for no other function.
    marked = [rule_function(m, 3) for m in methods(FinancialFFT.ChainRulesCore.frule) if m.module === FinancialFFT]
    @test isempty(setdiff(marked, constants))
    @test Set(marked) == Set(setdiff(constants, FinancialFFT.NOT_CHAINRULES))
    enzyme_extension = Base.get_extension(FinancialFFT, :FinancialFFTEnzymeCoreExt)
    inactive = [rule_function(m, 2) for m in methods(EnzymeRules.inactive) if m.module === enzyme_extension]
    @test Set(inactive) == Set(setdiff(constants, FinancialFFT.NOT_ENZYME))
    # Enzyme asks whether a rule applies to the arguments and never calls it: called here, for any number and type of them.
    @test all(f -> isnothing(EnzymeRules.inactive(f)) && isnothing(EnzymeRules.inactive(f, 1.0, [1.0], "")), setdiff(constants, FinancialFFT.NOT_ENZYME))
    is_primitive(f, mode) = Mooncake.is_primitive(Mooncake.DefaultCtx, mode, Tuple{typeof(f), Float64}, Base.get_world_counter())
    @testset "Mooncake, $mode" for mode in (Mooncake.ForwardMode, Mooncake.ReverseMode)
        @test Set(filter(f -> is_primitive(f, mode), constants)) == Set(setdiff(constants, FinancialFFT.NOT_MOONCAKE))
    end
end
