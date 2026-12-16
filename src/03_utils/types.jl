# Moves an array to the device of the mode: FinancialMonteCarlo.to_mode, whose CUDA extension makes CuArrays keeping the
# element type in an AbstractCudaMode.
adapt_array(x, mode) = FinancialMonteCarlo.to_mode(x, mode)
# The real floating-point type of the inputs, without their derivatives: grids, truncation ranges and the parameters of
# the methods are built in it, so that Float32 or BigFloat inputs are not promoted to Float64.
# Marked @non_differentiable and called without a closure, as the other constants of the methods: a
# ChainRulesCore.@ignore_derivatives block costs Zygote ~2.4 μs (0.7.20) for the closure it traces (#98).
float_type(x...) = float(promote_type(map(x_i -> typeof(v_value_mod(x_i)), x)...))
ChainRulesCore.@non_differentiable float_type(::Any...)
# The zero of the common type of x..., from their types, without arithmetic on the values. A Taylor series is the
# exception: its type says neither the order nor the JetSpace, so the TaylorSeries extension builds it from the values.
zero_promoted(x...) = zero_of_type(promote_type(map(typeof, x)...), x...)
zero_of_type(::Type{T}, x...) where {T} = zero(T)
# A parameter of a method (a constant for differentiation) in the floating-point type FT.
to_float_type(FT, x) = convert(FT, v_value_mod(x))
ChainRulesCore.@non_differentiable to_float_type(::Any, ::Any)
# Relative tolerance of a computation in FT that has 1e-14 in Float64: scaled by the machine epsilon.
scaled_tolerance(FT, toll) = FT(toll) * (eps(FT) / FT(eps(Float64)))
