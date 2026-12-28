module FinancialFFTCUDAExt

using FinancialFFT, FinancialMonteCarlo, CUDA
import FinancialFFT: grid_interpolate, float_type, zero_on_device

function __init__()
    CUDA.allowscalar(false)
end

# A number on the device is interpolated as an array of one point, then summed: scalar indexing is disallowed there.
# The zero is a constant for differentiation, marked where it is declared (src/03_utils/interpolation.jl, #189).
zero_on_device(k::Number) = CUDA.zeros(float_type(k), 1)
grid_interpolate(v::CuArray, x0, h, k::Number) = sum(grid_interpolate(v, x0, h, k .+ zero_on_device(k)))

end
