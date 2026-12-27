# Scalar hooks: the kernels call these instead of the functions of Base, and the extensions of the AD back-ends add
# methods for their number types where Base does not work or is not differentiable.

# Mooncake cannot differentiate the complex sqrt of Base: its extension overlays this hook.
sqrt_mod(x) = sqrt(x)
# DualNumbers has no sincos (JuliaDiff/DualNumbers.jl#106, PR #107): its extension overloads this hook. (HyperDualNumbers
# has real, imag, conj and sincos since 4.1.0, JuliaDiff/HyperDualNumbers.jl#43, which removed its overloads and the
# real_mod, imag_mod and conj_mod hooks.)
sincos_mod(x) = sincos(x)
# exp(x) of a characteristic function, or exactly zero where Re x < log(floatmin) / 2 (-43.7 in Float32, -354 in
# Float64): below sqrt(floatmin), about 1e-19 in Float32, the values add nothing above the rounding of a price, and on the
# CPU each operation on a subnormal costs tens of normal ones, in every kernel that reads them (#96: Float32 Heston
# pricing 2-10 times slower than Float64). The margin of sqrt(floatmin) keeps the products with the quadrature weights
# (down to about eps) normal too; floatmin / eps did not (Carr-Madan). The argument is replaced too, so no subnormal
# exponential is computed; the test is on the value (a constant for differentiation, and the derivatives there are as
# negligible). Every mode, the GPU included.
function exp_or_zero(x)
    x_r = v_value_mod(real(x))
    negligible = x_r < log(floatmin(typeof(x_r))) / 2
    e = exp(ifelse(negligible, zero(x), x))
    return ifelse(negligible, zero(e), e)
end
# real(exp(z)), without the imaginary part of the exponential (zero where exp_or_zero is).
exp_mod(x) = exp_or_zero(real(x)) * cos(imag(x))
# The value of a number without its derivatives: FinancialToolbox's innermost_value (#81, 0.8.9) for the dual numbers,
# tracked reals and Taylor series of every back-end, nested ones included. On IEEE floats the identity, inlined: there is
# nothing to strip, exp_or_zero calls it on every element, and Mooncake differentiates it as the identity instead of a
# primitive per element (innermost_value has a zero-derivative rule).
v_value_mod(s::Base.IEEEFloat) = s
v_value_mod(s::Number) = innermost_value(s)
# Quantities that are constants for differentiation (truncation ranges, grids): the value without derivatives. Use it
# inside a function marked @non_differentiable, which Zygote honors (and which keeps it from tracing the computation of the
# quantity). The value covers the dual numbers, the Taylor series and ReverseDiff, which does not honor the mark;
# Mooncake ignores the mark too, so its extension makes this hook a primitive with zero derivative.
ignore_derivatives_mod(x) = v_value_mod(x)
# On an array, one call: the broadcast is the same for every back-end, and Enzyme, whose extension marks the hook
# inactive, can tell that the result is a constant (a broadcast of the hook over an active array is not).
ignore_derivatives_mod(x::AbstractArray) = ignore_derivatives_mod.(x)
