# The pricing plans of FinancialMonteCarlo (init, solve, with_model, with_market; FinancialMonteCarlo.jl#94) for the
# Fourier methods: what does not depend on the payoff, or on the parameters, computed once.
# - A given grid (LewisMethod(A, N), CarrMadanMethod(A, Npow), CarrMadanLewisMethod(A, Npow)): the structure keeps the nodes,
#   their weights and the plans of the FFT; the values, for a LevyProcess, whose exponent is linear in the maturity, are the exponent at the
#   nodes for a maturity of 1, which every maturity shares; for Heston, the part of the exponent without the maturity (D-028).
# - A tolerance (LewisMethod(ε), CosMethod(ε), CarrMadanMethod(ε), CarrMadanLewisMethod(ε), a ControlVariate on LewisMethod(ε) or CarrMadanMethod(ε)): the structure keeps the size
#   chosen for each maturity, kind of payoff and range of strikes, at the parameters of the first price, and for COS the
#   optima of its range, where the search at other parameters starts (D-028). The grids differ by maturity, so no exponent is shared.
# - CosMethod(N) and the density methods keep nothing: their frequencies move with the range of each maturity.
# The prices are those of pricer, whose kernels (lewis_price, carr_madan_price, carr_madan_lewis_price) are called here.

# A given grid, in the floating-point type FT of the market (and of the model for Lewis) at init.
struct FixedGrid{FT, nodesType, weightsType, transformType} <: FinancialMonteCarlo.AbstractPlanStructure
    A::FT
    nodes::nodesType
    weights::weightsType # of Lewis; nothing for the FFT methods
    transform::transformType # of the FFT methods; nothing for Lewis
end

# The fixed method that a tolerance gave for each payoff: its maturity, kind (binary or not) and extreme strikes. A lock:
# the smiles of a plan may be priced by several threads.
struct SizedMethods{FT, methodType, transformsType} <: FinancialMonteCarlo.AbstractPlanStructure
    methods::Dict{Tuple{FT, Bool, FT, FT}, methodType}
    transforms::transformsType # the FFT of each length, or nothing
    lock::ReentrantLock
end
const ToleranceMethod = Union{LewisMethod{<:QuadratureTolerance}, ControlVariate{<:Union{LewisMethod{<:QuadratureTolerance}, CarrMadanMethod{<:FFTTolerance}}}, CosMethod{<:CosTolerance}, CarrMadanMethod{<:FFTTolerance}, CarrMadanLewisMethod{<:FFTTolerance}}
const GridMethod = Union{LewisMethod{<:QuadratureGrid}, CarrMadanMethod{<:FFTGrid}, CarrMadanLewisMethod{<:FFTGrid}}

# The floating-point type of the nodes, as pricer computes it: for the other types (a Float64 payoff on a Float32 plan) a
# plan prices with pricer.
plan_float_type(::LewisMethod, model, und, zero_rate, T) = lewis_float_type(model, und, zero_rate, T)
plan_float_type(method::ControlVariate, model, und, zero_rate, T) = plan_float_type(method.method, model, und, zero_rate, T)
plan_float_type(::AbstractIntegrationMethod, model, und, zero_rate, T) = fft_float_type(und, zero_rate, T)
ChainRulesCore.@non_differentiable plan_float_type(::Any, ::Any, ::Any, ::Any, ::Any)
# at init no maturity is known: one of the type of the spot
init_float_type(method, model, und, zero_rate) = plan_float_type(method, model, und, zero_rate, one(float_type(und.S0)))

# --- a given grid ---

function FinancialMonteCarlo.plan_structure(method::LewisMethod{<:QuadratureGrid}, model, und, zero_rate)
    A, N = to_float_type(init_float_type(method, model, und, zero_rate), method.grid.A), method.grid.N
    return FixedGrid(A, lewis_nodes(A, N, cld(N, 2), FinancialMonteCarlo.execution_mode(method))..., nothing)
end
function FinancialMonteCarlo.plan_structure(method::Union{CarrMadanMethod{<:FFTGrid}, CarrMadanLewisMethod{<:FFTGrid}}, model, und, zero_rate)
    FT, mode = init_float_type(method, model, und, zero_rate), FinancialMonteCarlo.execution_mode(method)
    A, N = to_float_type(FT, method.grid.A), 2^method.grid.Npow
    return FixedGrid(A, fft_nodes(A, N, mode), nothing, real_transform(FT, 2 * N, mode))
end

# The exponent of one maturity at the nodes of the plan.
grid_exponent(::Union{LewisMethod, CarrMadanLewisMethod}, structure::FixedGrid, model, T) = lewis_exponent(structure.nodes, model, T)
grid_exponent(method::CarrMadanMethod, structure::FixedGrid{FT}, model, T) where {FT} = carr_madan_exponent(structure.nodes, carr_madan_damping(model, T, to_float_type(FT, method.α)), model, T)
FinancialMonteCarlo.plan_values(method::GridMethod, structure::FixedGrid{FT}, model::FinancialMonteCarlo.LevyProcess) where {FT} = grid_exponent(method, structure, model, one(FT))
FinancialMonteCarlo.plan_values(::Union{LewisMethod{<:QuadratureGrid}, CarrMadanLewisMethod{<:FFTGrid}}, structure::FixedGrid, model::FinancialMonteCarlo.HestonProcess) = heston_grid_values(lewis_arguments(structure.nodes), model)
# The damping given, which the moments of Heston cap from some maturity on
FinancialMonteCarlo.plan_values(method::CarrMadanMethod{<:FFTGrid}, structure::FixedGrid{FT}, model::FinancialMonteCarlo.HestonProcess) where {FT} = heston_grid_values(carr_madan_arguments(structure.nodes, to_float_type(FT, method.α)), model)
maturity_exponent(::Nothing, method, structure, model, T) = grid_exponent(method, structure, model, T)
maturity_exponent(ψ, method, structure, model, T) = ψ .* T
maturity_exponent(values::HestonGridValues, method, structure, model, T) = maturity_exponent(values, T)
function maturity_exponent(values::HestonGridValues, method::CarrMadanMethod, structure::FixedGrid{FT}, model, T) where {FT}
    α = to_float_type(FT, method.α)
    return carr_madan_damping(model, T, α) == α ? maturity_exponent(values, T) : grid_exponent(method, structure, model, T)
end

function FinancialMonteCarlo.plan_price(model, und, zero_rate, method::GridMethod, structure::FixedGrid{FT}, values, payoff::FourierPayoff) where {FT}
    plan_float_type(method, model, und, zero_rate, payoff.T) === FT || return pricer(model, und, zero_rate, method, payoff)
    opt = FinancialMonteCarlo.to_mode(payoff, FinancialMonteCarlo.execution_mode(method))
    return grid_price(model, und, zero_rate, method, structure, maturity_exponent(values, method, structure, model, opt.T), opt)
end
grid_price(model, und, zero_rate, method::LewisMethod, structure, ψ, opt) = lewis_price(model, und, zero_rate, opt, ψ, structure.nodes, structure.weights, structure.A / (method.grid.N - 1), FinancialMonteCarlo.execution_mode(method))
grid_price(model, und, zero_rate, ::CarrMadanLewisMethod, structure, ψ, opt) = carr_madan_lewis_price(model, und, zero_rate, opt, ψ, structure.nodes, structure.A, structure.transform)
grid_price(model, und, zero_rate, method::CarrMadanMethod, structure::FixedGrid{FT}, ψ, opt) where {FT} = carr_madan_price(model, und, zero_rate, opt, ψ, structure.nodes, carr_madan_damping(model, opt.T, to_float_type(FT, method.α)), structure.A, structure.transform)

# --- a tolerance ---

# The method with given sizes that prices payoff as the tolerance does at these parameters, in the float type FT.
function fixed_method(::Type{FT}, method::LewisMethod, model, und, zero_rate, payoff) where {FT}
    A, N = quadrature_grid(method.grid, method, model, und, zero_rate, payoff)
    return LewisMethod(to_float_type(FT, A), N, method.mode)
end
function fixed_method(::Type{FT}, method::CarrMadanMethod, model, und, zero_rate, payoff) where {FT}
    A, Npow = fft_grid(method.grid, method, model, und, zero_rate, payoff)
    return CarrMadanMethod(FFTGrid(to_float_type(FT, A), Npow), method.α, method.mode)
end
function fixed_method(::Type{FT}, method::CarrMadanLewisMethod, model, und, zero_rate, payoff) where {FT}
    A, Npow = fft_grid(method.grid, method, model, und, zero_rate, payoff)
    return CarrMadanLewisMethod(FFTGrid(to_float_type(FT, A), Npow), method.mode)
end
function fixed_method(::Type{FT}, method::CosMethod, model, und, zero_rate, payoff) where {FT}
    optima, tail, N = cos_tolerance_choice(method.grid, model, und, zero_rate, payoff)
    lower, upper = kept_optimum(FT, -1, optima[1], model, payoff.T, log(tail[1])), kept_optimum(FT, 1, optima[2], model, payoff.T, log(tail[2]))
    return CosMethod(CosPlannedTerms(N, map(t -> to_float_type(FT, t), tail), lower, upper), method.mode)
end
function fixed_method(::Type{FT}, method::ControlVariate, model, und, zero_rate, payoff) where {FT}
    difference = ModelDifference(model, control_reference(method.reference, model, payoff.T))
    return ControlVariate(fixed_method(FT, method.method, difference, und, zero_rate, payoff), method.reference)
end
fixed_method_type(::Type{FT}, method) where {FT} = fixed_method_type(FT, typeof(method))
fixed_method_type(::Type{FT}, ::Type{ControlVariate{M, R}}) where {FT, M, R} = ControlVariate{fixed_method_type(FT, M), R}
fixed_method_type(::Type{FT}, ::Type{<:LewisMethod{<:QuadratureTolerance, modeType}}) where {FT, modeType} = LewisMethod{QuadratureGrid{FT, Int}, modeType}
fixed_method_type(::Type{FT}, ::Type{<:CosMethod{<:CosTolerance, modeType}}) where {FT, modeType} = CosMethod{CosPlannedTerms{Int, FT}, modeType}
fixed_method_type(::Type{FT}, ::Type{<:CarrMadanMethod{<:FFTTolerance, αType, modeType}}) where {FT, αType, modeType} = CarrMadanMethod{FFTGrid{FT, Int}, αType, modeType}
fixed_method_type(::Type{FT}, ::Type{<:CarrMadanLewisMethod{<:FFTTolerance, modeType}}) where {FT, modeType} = CarrMadanLewisMethod{FFTGrid{FT, Int}, modeType}
# the FFTs by length, one type each: that of the shortest one
plan_transforms(::Type{FT}, ::AbstractIntegralMethod) where {FT} = nothing
plan_transforms(::Type{FT}, method::AbstractFFTMethod) where {FT} = Dict{Int, typeof(real_transform(FT, 16, method.mode))}()

function FinancialMonteCarlo.plan_structure(method::ToleranceMethod, model, und, zero_rate)
    FT = init_float_type(method, model, und, zero_rate)
    methods, transforms = Dict{Tuple{FT, Bool, FT, FT}, fixed_method_type(FT, method)}(), plan_transforms(FT, method)
    return SizedMethods{FT, valtype(methods), typeof(transforms)}(methods, transforms, ReentrantLock())
end

# The key of a payoff, from the values of its maturity and strikes.
function payoff_key(::Type{FT}, payoff) where {FT}
    K_min, K_max = extrema(v_value_mod.(payoff.K))
    return to_float_type(FT, payoff.T), payoff isa BinaryPayoff, to_float_type(FT, K_min), to_float_type(FT, K_max)
end
# The fixed method of a payoff: chosen at the first one with its key, at the parameters of that price, then kept.
function planned_method(structure::SizedMethods{FT}, method, model, und, zero_rate, payoff) where {FT}
    key = payoff_key(FT, payoff)
    return @lock structure.lock get!(() -> fixed_method(FT, method, model, und, zero_rate, payoff), structure.methods, key)
end
planned_transform(structure::SizedMethods{FT}, method::AbstractFFTMethod) where {FT} = @lock structure.lock get!(() -> real_transform(FT, 2 * 2^method.grid.Npow, method.mode), structure.transforms, 2 * 2^method.grid.Npow)
ChainRulesCore.@non_differentiable planned_method(::Any, ::Any, ::Any, ::Any, ::Any, ::Any)
ChainRulesCore.@non_differentiable planned_transform(::Any, ::Any)

function FinancialMonteCarlo.plan_price(model, und, zero_rate, method::ToleranceMethod, structure::SizedMethods{FT}, values, payoff::FourierPayoff) where {FT}
    plan_float_type(method, model, und, zero_rate, payoff.T) === FT || return pricer(model, und, zero_rate, method, payoff)
    return sized_price(model, und, zero_rate, planned_method(structure, method, model, und, zero_rate, payoff), structure, payoff)
end
sized_price(model, und, zero_rate, method::AbstractIntegralMethod, structure, payoff) = pricer(model, und, zero_rate, method, payoff)
function sized_price(model, und, zero_rate, method::AbstractFFTMethod, structure::SizedMethods, payoff)
    mode = FinancialMonteCarlo.execution_mode(method)
    grid = FixedGrid(method.grid.A, fft_nodes(method.grid.A, 2^method.grid.Npow, mode), nothing, planned_transform(structure, method))
    opt = FinancialMonteCarlo.to_mode(payoff, mode)
    return grid_price(model, und, zero_rate, method, grid, grid_exponent(method, grid, model, opt.T), opt)
end

# The sizes at other parameters (FinancialCalibrator.jl#47, #55): kept where they cover the ones required there, else
# replaced by ones that cover both, so that they only grow and a calibration does not move back and forth between two.
function FinancialMonteCarlo.widen!(model, und, zero_rate, method::ToleranceMethod, structure::SizedMethods{FT}, payoff::FourierPayoff) where {FT}
    plan_float_type(method, model, und, zero_rate, payoff.T) === FT || return false
    key = payoff_key(FT, payoff)
    required = fixed_method(FT, method, model, und, zero_rate, payoff)
    return @lock structure.lock begin
        chosen = get!(structure.methods, key, required)
        covers(method_grid(chosen), method_grid(required)) && return false
        structure.methods[key] = with_grid(chosen, grid_union(method_grid(chosen), method_grid(required)))
        true
    end
end
method_grid(method) = method.grid
method_grid(method::ControlVariate) = method_grid(method.method)
with_grid(method::ControlVariate, grid) = ControlVariate(with_grid(method.method, grid), method.reference)
with_grid(method::LewisMethod, grid) = LewisMethod(grid, method.mode)
with_grid(method::CosMethod, grid) = CosMethod(grid, method.mode)
with_grid(method::CarrMadanMethod, grid) = CarrMadanMethod(grid, method.α, method.mode)
with_grid(method::CarrMadanLewisMethod, grid) = CarrMadanLewisMethod(grid, method.mode)

# The sizes required at a point follow its parameters (D-030), and a union of the exact sizes is short at the next point by a term, or by the last digits of
# a tail, and by rounding at the same point: a calibration then starts again for nothing. So a plan grows to the required sizes and a margin
# (D-032): 1/32 of a range, a spacing or the terms, an eighth of a tail. covers has none: what it accepts meets the tolerance.
with_margin(size) = 33 * size / 32

# Lewis: as wide, and its nodes as close: the truncation error falls with A and the aliasing error with the spacing
# 2A / (N - 1). The union is the wider range at the finer spacing, with an odd number of nodes, as quadrature_grid.
covers(chosen::QuadratureGrid, required::QuadratureGrid) = chosen.A >= required.A && chosen.A * (required.N - 1) <= required.A * (chosen.N - 1)
function grid_union(chosen::QuadratureGrid, required::QuadratureGrid)
    nodes_over_A = max((chosen.N - 1) / chosen.A, with_margin((required.N - 1) / required.A))
    half = ceil(Int, max(chosen.A, with_margin(required.A)) * nodes_over_A / 2)
    return QuadratureGrid(2 * half / nodes_over_A, 2 * half + 1)
end
# The FFT methods: A as large (the strike step π / A of the interpolation and the truncation) and the strike grid
# [-b, b), b = π N / A, as wide (the aliasing). The union has both, the spare nodes in A, as fft_grid_parameters. No margin: a required grid has no spare
# nodes left, and the next length is twice as long. Where it covers the chosen one it is the union, without rounding.
covers(chosen::FFTGrid, required::FFTGrid) = chosen.A >= required.A && required.A * 2^chosen.Npow >= chosen.A * 2^required.Npow
function grid_union(chosen::FFTGrid, required::FFTGrid)
    covers(required, chosen) && return required
    # N / A of the wider strike grid
    N_over_A = max(2^chosen.Npow / chosen.A, 2^required.Npow / required.A)
    Npow = ceil(Int, log2(max(chosen.A, required.A) * N_over_A))
    return FFTGrid(2^Npow / N_over_A, Npow)
end
# COS: a tail as small (a range as wide), and terms that reach the same frequency on it. A smaller tail widens the range,
# and the terms needed grow with its width: scaled by the ratio of the logs of the tails, never below the ratio of the widths (that of a
# Gaussian tail is its square root, an exponential tail adds a constant, and the spread of the strikes does not scale).
scaled_terms(grid::CosPlannedTerms, tail) = ceil(Int, grid.N * max(maximum(map((t, chosen) -> log(t) / log(chosen), tail, grid.tail)), one(eltype(tail))))
covers(chosen::CosPlannedTerms, required::CosPlannedTerms) = all(map(<=, chosen.tail, required.tail)) && chosen.N >= scaled_terms(required, chosen.tail)
# The optima of the later parameters: only where a search starts.
function grid_union(chosen::CosPlannedTerms, required::CosPlannedTerms)
    tail = map((t, t_required) -> min(t, 7 * t_required / 8), chosen.tail, required.tail)
    return CosPlannedTerms(max(scaled_terms(chosen, tail), ceil(Int, with_margin(scaled_terms(required, tail)))), tail, required.lower, required.upper)
end
