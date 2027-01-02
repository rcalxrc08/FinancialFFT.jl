# The constants for differentiation (#166): one list for the three rule systems, which do not read each other's marks.
# Included last, since it names functions of every stage. ChainRules (Zygote) reads the @non_differentiable next to each
# function; the extensions of Enzyme and Mooncake define their rules in a loop over this list. What a back-end leaves out is
# below, with the reason. test/constants_test.jl compares the list with the marks and with the rules of the extensions: a
# function missing here fails there, where it would give a wrong derivative without an error.
# The rules are for any number and type of arguments: a function of the list has no method to be differentiated, and its
# result shares no array with its arguments.

# The checks of the constructors.
const CHECKS = (check_fft_grid, check_tolerance, check_damping, check_nodes, check_cos_tail, check_lewis, check_density_method)
const CONSTANTS = (
    # the hooks that strip derivatives. On an array ignore_derivatives_mod is one call: Mooncake differentiates its broadcast
    # as the identity on the GPU (#106)
    v_value_mod,
    ignore_derivatives_mod,
    CHECKS...,
    # the Chernoff range: the search of its optima (CosMethod differentiates the range at constant optima, #64)
    exponential_moment_bound,
    chernoff_optimum,
    chernoff_optimum_and_bound,
    chernoff_optimum_constant,
    polished_optimum,
    # the range of the densities as a whole: on Julia 1.11 Enzyme inlines the hooks broadcast over the tuple of its ends and
    # differentiates them, which moves the grid of FFTDensityInverter and gives wrong scores without an error
    compute_chernorff_limits,
    # types, lengths and indices
    float_type,
    to_float_type,
    transform_length,
    clenshaw_last_index,
    fft_density_length,
    # the node at the left of a point of FFTDensity
    stencil_index,
    # integer index arrays: Mooncake would broadcast them over its dual numbers, which on the GPU fails in floor(Int, ·) (#63)
    gridding_stencil,
    # the zero that makes a number an array on the device, whose method is in the extension of CUDA (#189)
    zero_on_device,
    # the weights of the adjoint of brfft_mod
    brfft_adjoint_weights,
    # the size that a tolerance gives (#167)
    fixed_size,
    # the grids, nodes and weights of the pricers, and what a plan keeps of them
    carr_madan_damping,
    carr_madan_weights,
    carr_madan_lewis_weights,
    # the constants of the sum at the strikes
    gridding_exponent,
    gridding_factor,
    fft_nodes,
    fft_float_type,
    lewis_nodes,
    lewis_float_type,
    # the arguments of the exponent at the nodes of a plan
    cos_bound_and_terms,
    cos_fixed_method,
    cos_term_indices,
    cos_first_term_flags,
    # the nodes of a ControlVariate (#99)
    difference_method,
    plan_float_type,
    # a dictionary behind a lock (FinancialMonteCarlo.jl#94)
    planned_method,
    planned_transform,
    # the sizes, the layout and the flags of a surface in one batch (#92)
    surface_sizes,
    surface_constants,
    surface_offsets,
    flat_calls,
    # the densities. check_density_values returns nothing, but without a rule Enzyme and Mooncake differentiate its sum
    check_density_values,
    density_range,
    inside_range,
    density_integration_grid,
    constant_integration_grid,
    cos_density_frequencies,
    cos_series_weights,
    cos_density_strike_sums,
    log_moneyness_value,
    fft_density_nodes,
    density_stencils
)

# Not marked @non_differentiable: they run inside a marked function. Elsewhere Zygote
# differentiates the hooks as the identity on floats (#106).
const NOT_CHAINRULES = (v_value_mod, ignore_derivatives_mod, exponential_moment_bound, chernoff_optimum, chernoff_optimum_and_bound, compute_chernorff_limits, density_integration_grid)
# Not inactive for Enzyme. The first ones need no rule: a check returns nothing, a length and the signs are integers. The
# frequencies of CosDensity are stored next to its active coefficients, and a constant array there needs runtime activity (D-014).
const NOT_ENZYME = (CHECKS..., transform_length, cos_density_frequencies)
# Not a primitive of Mooncake: exp_or_zero calls it on every element, and on IEEE floats it is the identity, inlined (mods.jl).
const NOT_MOONCAKE = (v_value_mod,)
