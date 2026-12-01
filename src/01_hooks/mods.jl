# Scalar hooks: the kernels call these instead of the functions of Base, and the extensions of the AD back-ends add
# methods for their number types where Base does not work or is not differentiable.

# HyperDualNumbers defines neither real, imag nor conj for its complex hyper-duals, Hyper{<:Complex}
# (JuliaDiff/HyperDualNumbers.jl#38, open since 2022; PR #43 adds them): its extension overloads these three hooks, the
# only one that does.
# Every other back-end goes through Base. Once they exist upstream, the hooks and the overloads can go.
real_mod(x) = real(x)
imag_mod(x) = imag(x)
conj_mod(x) = conj(x)
# Mooncake cannot differentiate the complex sqrt of Base: its extension overlays this hook.
sqrt_mod(x) = sqrt(x)
# DualNumbers and HyperDualNumbers have no sincos (JuliaDiff/DualNumbers.jl#106, PR #107; JuliaDiff/HyperDualNumbers.jl#43): their
# extensions overload this hook.
sincos_mod(x) = sincos(x)
# exp(x) of a characteristic function, or exactly zero where Re x < log(floatmin) / 2 (-43.7 in Float32, -354 in
# Float64): below sqrt(floatmin), about 1e-19 in Float32, the values add nothing above the rounding of a price, and on the
# CPU each operation on a subnormal costs tens of normal ones, in every kernel that reads them (#96: Float32 Heston
# pricing 2-10 times slower than Float64). The margin of sqrt(floatmin) keeps the products with the quadrature weights
# (down to about eps) normal too; floatmin / eps did not (Carr-Madan). The argument is replaced too, so no subnormal
# exponential is computed; the test is on the value (a constant for differentiation, and the derivatives there are as
# negligible). Every mode, the GPU included.
function exp_or_zero(x)
    x_r = v_value_mod(real_mod(x))
    negligible = x_r < log(floatmin(typeof(x_r))) / 2
    e = exp(ifelse(negligible, zero(x), x))
    return ifelse(negligible, zero(e), e)
end
# real(exp(z)), without the imaginary part of the exponential (zero where exp_or_zero is).
exp_mod(x) = exp_or_zero(real_mod(x)) * cos(imag_mod(x))
# The value of a number without its derivatives (extensions: the value of a dual, of a tracked real, the constant term
# of a Taylor series).
v_value_mod(s::Real) = s
# Quantities that are constants for differentiation (truncation ranges, grids): the value without derivatives. Use it
# inside ChainRulesCore.@ignore_derivatives, which Zygote honors (and which keeps it from tracing the computation of the
# quantity). The value covers the dual numbers, the Taylor series and ReverseDiff, which does not honor the macro;
# Mooncake ignores the macro too, so its extension makes this hook a primitive with zero derivative.
ignore_derivatives_mod(x) = v_value_mod(x)
# On an array, one call: the broadcast is the same for every back-end, and Enzyme, whose extension marks the hook
# inactive, can tell that the result is a constant (a broadcast of the hook over an active array is not).
ignore_derivatives_mod(x::AbstractArray) = ignore_derivatives_mod.(x)
