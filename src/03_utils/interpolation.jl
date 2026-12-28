# Lagrange polynomial through the nodes -2, …, 3 at t in [0, 1]: interpolation of order h⁶ on a uniform grid of step h.
# The six terms are paired around t = 1/2, where the products of t + 2, …, t - 3 are symmetric.
@muladd function lagrange_quintic(t, v_m2, v_m1, v_0, v_1, v_2, v_3)
    tp2, tp1, tm1, tm2, tm3 = t + 2, t + 1, t - 1, t - 2, t - 3
    a, b, c = t * tm1, tp2 * tm3, tp1 * tm2
    return b * c * (t * v_1 - tm1 * v_0) / 12 + a * b * (tm2 * v_m1 - tp1 * v_2) / 24 + a * c * (tp2 * v_3 - tm3 * v_m2) / 120
end
# Node at the left of s (a position in steps from the first node, 0-based), moved inwards within three nodes of the ends,
# so that the six nodes of the stencil exist.
lagrange_stencil(s, n) = clamp(floor(Int, v_value_mod(s)), 2, n - 4)
# The stencils of an array of points: the left nodes and their five neighbours, as six index arrays.
function lagrange_stencils(s::AbstractArray, n)
    idx = lagrange_stencil.(s, n)
    return idx, idx .- 1, idx .+ 1, idx .+ 2, idx .+ 3, idx .+ 4
end
ChainRulesCore.@non_differentiable lagrange_stencil(::Any, ::Any)
ChainRulesCore.@non_differentiable lagrange_stencils(::Any, ::Any)

# Values v on the uniform grid x0 + h j, j = 0, …, length(v) - 1, interpolated at k, a number or an array, from the six
# nodes around each point. Gathers only, whose pullback is a scatter: every back-end differentiates it, on the device
# too. The grid is a constant for differentiation. The node i (0-based) is v[i + 1].
function grid_interpolate(v, x0, h, k::Number)
    s = (k - x0) / h
    i = lagrange_stencil(s, length(v))
    return lagrange_quintic(s - i, v[i-1], v[i], v[i+1], v[i+2], v[i+3], v[i+4])
end
function grid_interpolate(v, x0, h, k::AbstractArray)
    s = @. (k - x0) / h
    i, i_m1, i_1, i_2, i_3, i_4 = lagrange_stencils(s, length(v))
    return lagrange_quintic.(s .- i, v[i_m1], v[i], v[i_1], v[i_2], v[i_3], v[i_4])
end

# One zero on the device, of the float type of a number: the extension of CUDA has the only method, for its grid_interpolate
# of a number. Declared here for the mark and for the list of src/01_hooks/constants.jl, which cannot name a function of an
# extension.
function zero_on_device end
ChainRulesCore.@non_differentiable zero_on_device(::Any)
