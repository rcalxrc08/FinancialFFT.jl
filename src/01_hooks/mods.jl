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
@inline function exp_or_zero(exponential::F, x) where {F}
    x_r = v_value_mod(real(x))
    negligible = x_r < log(floatmin(typeof(x_r))) / 2
    e = exponential(ifelse(negligible, zero(x), x))
    return ifelse(negligible, zero(e), e)
end
exp_or_zero(x) = exp_or_zero(exp, x)
# The same and sincos for the elements of an array (D-039): branch-free, so that the loop vectorizes, for Float32, Float64 and ForwardDiff's duals of them, the
# functions of Base for the other numbers. For a single number they cost more than those of Base.
const PlainFloat = Union{Float32, Float64}
@inline exp_lane(x) = exp_or_zero(BranchFreeMath.exp, x)
# sincos of BranchFreeMath is NaN above its range (1e6 in Float32, where the phase has an error of 0.06): (0, 0) there, as a term with a random phase,
# so that a term whose amplitude is negligible does not make the sum NaN.
sincos_lane(x) = sincos_mod(x)
@inline sincos_lane(x::PlainFloat) = sincos_in_range(x)
@inline function sincos_in_range(x)
    in_range = abs(v_value_mod(x)) <= BranchFreeMath.sincos_max(typeof(v_value_mod(x)))
    s, c = BranchFreeMath.sincos(ifelse(in_range, x, zero(x)))
    return ifelse(in_range, s, zero(s)), ifelse(in_range, c, zero(c))
end
# cos alone: for the other numbers sincos is work for nothing.
cos_lane(x) = cos(x)
@inline cos_lane(x::PlainFloat) = last(sincos_lane(x))
# real(exp(z)) of an element, without the imaginary part of the exponential (zero where exp_or_zero is).
@inline exp_mod(x) = exp_lane(real(x)) * cos_lane(imag(x))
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
