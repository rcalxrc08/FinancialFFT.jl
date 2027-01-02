# The pricing plans of FinancialMonteCarlo (init, solve, with_model, with_market; FinancialMonteCarlo.jl#94) for the
# Fourier methods: what does not depend on the payoff, or on the parameters, computed once.
# - A given grid (LewisMethod(A, N), CarrMadanMethod(A, Npow), CarrMadanLewisMethod(A, Npow)): the structure keeps the nodes,
#   their weights and the plans of the FFT; the values, for a LevyProcess, whose exponent is linear in the maturity, are the exponent at the
#   nodes for a maturity of 1, which every maturity shares. Nothing for the other models: their exponent is evaluated at each maturity (D-039).
# - A tolerance, whatever the method, and a ControlVariate on one: the structure keeps the size that fixed_size
#   chose for each maturity, kind of payoff and range of strikes, at the parameters of the first price, and for COS the
#   optima of its range, where the search at other parameters starts (D-028). The grids differ by maturity, so no exponent is shared.
#   A new method is planned by its supertype alone (#167).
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
    return FixedGrid(A, fft_nodes(A, N, mode), nothing, real_transform(FT, 4 * N, mode))
end

# The exponent of one maturity at the nodes of the plan.
grid_exponent(::Union{LewisMethod, CarrMadanLewisMethod}, structure::FixedGrid, model, T) = lewis_exponent(structure.nodes, model, T)
grid_exponent(method::CarrMadanMethod, structure::FixedGrid{FT}, model, T) where {FT} = carr_madan_exponent(structure.nodes, carr_madan_damping(model, T, to_float_type(FT, method.α)), model, T)
FinancialMonteCarlo.plan_values(method::AbstractIntegrationMethod, structure::FixedGrid{FT}, model::FinancialMonteCarlo.LevyProcess) where {FT} = grid_exponent(method, structure, model, one(FT))
maturity_exponent(::Nothing, method, structure, model, T) = grid_exponent(method, structure, model, T)
maturity_exponent(ψ, method, structure, model, T) = ψ .* T

function FinancialMonteCarlo.plan_price(model, und, zero_rate, method::AbstractIntegrationMethod, structure::FixedGrid{FT}, values, payoff::FourierPayoff) where {FT}
    plan_float_type(method, model, und, zero_rate, payoff.T) === FT || return pricer(model, und, zero_rate, method, payoff)
    opt = FinancialMonteCarlo.to_mode(payoff, FinancialMonteCarlo.execution_mode(method))
    return grid_price(model, und, zero_rate, method, structure, maturity_exponent(values, method, structure, model, opt.T), opt)
end
grid_price(model, und, zero_rate, method::LewisMethod, structure, ψ, opt) = lewis_price(model, und, zero_rate, opt, ψ, structure.nodes, structure.weights, structure.A / (method.grid.N - 1), FinancialMonteCarlo.execution_mode(method))
grid_price(model, und, zero_rate, ::CarrMadanLewisMethod, structure, ψ, opt) = carr_madan_lewis_price(model, und, zero_rate, opt, ψ, structure.nodes, structure.A, structure.transform)
grid_price(model, und, zero_rate, method::CarrMadanMethod, structure::FixedGrid{FT}, ψ, opt) where {FT} = carr_madan_price(model, und, zero_rate, opt, ψ, structure.nodes, carr_madan_damping(model, opt.T, to_float_type(FT, method.α)), structure.A, structure.transform)

# --- a tolerance ---

# Any method with a tolerance, a ControlVariate on one included, by the sizing in its supertype (#167).
function FinancialMonteCarlo.plan_structure(method::Union{AbstractIntegrationMethod{<:Tolerance}, ControlVariate{<:AbstractIntegrationMethod{<:Tolerance}}}, model, und, zero_rate)
    FT = init_float_type(method, model, und, zero_rate)
    # The type of the sized methods, by inference, as that of the elements of an empty broadcast: kept_grid makes it the same for every payoff, so an option stands for all.
    M = Base.promote_op(sized_method, Type{FT}, typeof(method), typeof(model), typeof(und), typeof(zero_rate), typeof(EuropeanOption(one(FT), one(FT))))
    methods, transforms = Dict{Tuple{FT, Bool, FT, FT}, M}(), plan_transforms(FT, method)
    return SizedMethods{FT, M, typeof(transforms)}(methods, transforms, ReentrantLock())
end
# The method with the size that a plan keeps for payoff, in the float type FT.
function sized_method(::Type{FT}, method, model, und, zero_rate, payoff) where {FT}
    sized = fixed_size(method, model, und, zero_rate, payoff)
    return with_grid(sized, kept_grid(FT, method_grid(sized), model, payoff.T))
end
# A size as a plan keeps it: its numbers in the type FT, and the optima of COS with what starts a search at other parameters.
kept_grid(::Type, grid, model, T) = grid
kept_grid(::Type{FT}, grid::QuadratureGrid, model, T) where {FT} = QuadratureGrid(to_float_type(FT, grid.A), grid.N)
kept_grid(::Type{FT}, grid::FFTGrid, model, T) where {FT} = FFTGrid(to_float_type(FT, grid.A), grid.Npow)
kept_grid(::Type{FT}, grid::CosPlannedTerms, model, T) where {FT} = CosPlannedTerms(grid.N, map(t -> to_float_type(FT, t), grid.tail), kept_optimum(FT, -1, grid.lower, model, T, log(grid.tail[1])), kept_optimum(FT, 1, grid.upper, model, T, log(grid.tail[2])))
# The FFTs by length, one type each: that of the shortest one. For the methods whose kernels take them, the others price with pricer.
plan_transforms(::Type, method) = nothing
plan_transforms(::Type{FT}, method::Union{CarrMadanMethod, CarrMadanLewisMethod}) where {FT} = Dict{Int, typeof(real_transform(FT, 16, method.mode))}()

# The key of a payoff, from the values of its maturity and strikes.
function payoff_key(::Type{FT}, payoff) where {FT}
    K_min, K_max = extrema(v_value_mod.(payoff.K))
    return to_float_type(FT, payoff.T), payoff isa BinaryPayoff, to_float_type(FT, K_min), to_float_type(FT, K_max)
end
# The fixed method of a payoff: chosen at the first one with its key, at the parameters of that price, then kept.
function planned_method(structure::SizedMethods{FT}, method, model, und, zero_rate, payoff) where {FT}
    key = payoff_key(FT, payoff)
    return @lock structure.lock get!(() -> sized_method(FT, method, model, und, zero_rate, payoff), structure.methods, key)
end
planned_transform(structure::SizedMethods{FT}, method) where {FT} = @lock structure.lock get!(() -> real_transform(FT, 4 * 2^method.grid.Npow, method.mode), structure.transforms, 4 * 2^method.grid.Npow)
ChainRulesCore.@non_differentiable planned_method(::Any, ::Any, ::Any, ::Any, ::Any, ::Any)
ChainRulesCore.@non_differentiable planned_transform(::Any, ::Any)

function FinancialMonteCarlo.plan_price(model, und, zero_rate, method::AbstractIntegrationMethod, structure::SizedMethods{FT}, values, payoff::FourierPayoff) where {FT}
    plan_float_type(method, model, und, zero_rate, payoff.T) === FT || return pricer(model, und, zero_rate, method, payoff)
    return sized_price(model, und, zero_rate, planned_method(structure, method, model, und, zero_rate, payoff), structure, payoff)
end
sized_price(model, und, zero_rate, method, ::SizedMethods{<:Any, <:Any, Nothing}, payoff) = pricer(model, und, zero_rate, method, payoff)
function sized_price(model, und, zero_rate, method, structure::SizedMethods, payoff)
    mode = FinancialMonteCarlo.execution_mode(method)
    grid = FixedGrid(method.grid.A, fft_nodes(method.grid.A, 2^method.grid.Npow, mode), nothing, planned_transform(structure, method))
    opt = FinancialMonteCarlo.to_mode(payoff, mode)
    return grid_price(model, und, zero_rate, method, grid, grid_exponent(method, grid, model, opt.T), opt)
end

# The sizes at other parameters (FinancialCalibrator.jl#47, #55): kept where they cover the ones required there, else
# replaced by ones that cover both, so that they only grow and a calibration does not move back and forth between two.
function FinancialMonteCarlo.widen!(model, und, zero_rate, method::AbstractIntegrationMethod, structure::SizedMethods{FT}, payoff::FourierPayoff) where {FT}
    plan_float_type(method, model, und, zero_rate, payoff.T) === FT || return false
    key = payoff_key(FT, payoff)
    required = sized_method(FT, method, model, und, zero_rate, payoff)
    return @lock structure.lock begin
        chosen = get!(structure.methods, key, required)
        covers(method_grid(chosen), method_grid(required)) && return false
        structure.methods[key] = with_grid(chosen, grid_union(method_grid(chosen), method_grid(required)))
        true
    end
end
method_grid(method) = method.grid
method_grid(method::ControlVariate) = method_grid(method.method)
with_grid(method, grid) = @set method.grid = grid
with_grid(method::ControlVariate, grid) = @set method.method = with_grid(method.method, grid)

# The sizes required at a point follow its parameters (D-030), and a union of the exact sizes is short at the next point by a term, or by the last digits of
# a tail, and by rounding at the same point: a calibration then starts again for nothing. So a plan grows to the required sizes and a margin
# (D-032): 1/32 of a range, a spacing or the terms, an eighth of a tail. covers has none: what it accepts meets the tolerance.
with_margin(size) = 33 * size / 32

# A tolerance that a ControlVariate leaves to its method (difference_size) is no size: nothing to grow.
covers(::Tolerance, ::Tolerance) = true
# Lewis: as wide, and its nodes as close: the truncation error falls with A and the aliasing error with the spacing
# 2A / (N - 1). The union is the wider range at the finer spacing, with an odd number of nodes, as lewis_grid.
covers(chosen::QuadratureGrid, required::QuadratureGrid) = chosen.A >= required.A && chosen.A * (required.N - 1) <= required.A * (chosen.N - 1)
function grid_union(chosen::QuadratureGrid, required::QuadratureGrid)
    nodes_over_A = max((chosen.N - 1) / chosen.A, with_margin((required.N - 1) / required.A))
    half = ceil(Int, max(chosen.A, with_margin(required.A)) * nodes_over_A / 2)
    return QuadratureGrid(2 * half / nodes_over_A, 2 * half + 1)
end
# The FFT methods: A as large (the truncation) and the period 2b of the prices in the log-strike, b = π N / A, as long (the
# aliasing). The union has both, the spare nodes in A, as fft_grid_parameters. No margin: a required grid has no spare
# nodes left, and the next length is twice as long. Where it covers the chosen one it is the union, without rounding.
covers(chosen::FFTGrid, required::FFTGrid) = chosen.A >= required.A && required.A * 2^chosen.Npow >= chosen.A * 2^required.Npow
function grid_union(chosen::FFTGrid, required::FFTGrid)
    covers(required, chosen) && return required
    # N / A of the longer period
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

# A surface: in one batch where the mode has one (surface_batch.jl). The two methods differ in the structure only: with one for both, a call is ambiguous with the
# method of FinancialMonteCarlo for any plan.
FinancialMonteCarlo.plan_price(model, und, zero_rate, method::AbstractIntegrationMethod, structure::FinancialMonteCarlo.AbstractPlanStructure, values, surface::FinancialMonteCarlo.AbstractSurface) = surface_price_of(FinancialMonteCarlo.execution_mode(method), model, und, zero_rate, method, structure, values, surface)
FinancialMonteCarlo.plan_price(model, und, zero_rate, method::AbstractIntegrationMethod, structure::Nothing, values, surface::FinancialMonteCarlo.AbstractSurface) = surface_price_of(FinancialMonteCarlo.execution_mode(method), model, und, zero_rate, method, structure, values, surface)
# The prices of a surface without a plan: the same code without a structure. Not a plan made for one call (D-043): it prepares the FFTs of each length, which dual
# numbers do not use, and the Jacobians of the Carr-Madan methods on the CPU took 1.4 times longer.
pricer(mcProcess::FinancialMonteCarlo.BaseProcess, und::FinancialMonteCarlo.AbstractUnderlying, zero_rate::FinancialMonteCarlo.AbstractZeroRateCurve, method::AbstractIntegrationMethod, surface::FinancialMonteCarlo.AbstractSurface) = surface_price_of(FinancialMonteCarlo.execution_mode(method), mcProcess, und, zero_rate, method, nothing, nothing, surface)
