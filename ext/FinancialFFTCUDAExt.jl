module FinancialFFTCUDAExt

using FinancialFFT, FinancialMonteCarlo, CUDA
import FinancialFFT: grid_sum, float_type, zero_on_device

function __init__()
    CUDA.allowscalar(false)
end

# One point on the device is an array of one point, whose value is summed: scalar indexing is disallowed there.
# The zero is a constant for differentiation, marked where it is declared (src/03_utils/gridding.jl, #189).
zero_on_device(k::Number) = CUDA.zeros(float_type(k), 1)
grid_sum(g::CuArray, h, k::Number) = sum(grid_sum(g, h, k .+ zero_on_device(k)))

end
