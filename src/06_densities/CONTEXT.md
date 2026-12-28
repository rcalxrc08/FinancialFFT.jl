# Stage 06: densities

The `density` interface, `CosDensity`, `FFTDensity` and the pricer of every density method.

## Inputs

| Load | Why |
|:--|:--|
| `density.jl` | `density`, `AbstractDensity`, `density_values` |
| `utils_density.jl` | `DensityGrid(N, M)`, the given size of both methods, `density_range` (constant for differentiation), `mask_outside_range`, `density_integral_price`, `density_integration_grid` |
| `cos_density.jl` | `CosDensityMethod`, `CosDensity`, `density_value`/`density_array`, `density_array_points` (the points eight at a time, #123) |
| `fft_density.jl` | `FFTDensityInverter`, `FFTDensity`, `fft_density_values`, `lagrange_cubic` |
| `references/densities.md` | the interface, the two density types, the Hermitian FFT and its measurements |
| `references/range.md` | the range the densities live on |
| `references/autodiff.md` | Enzyme and the `Ref` broadcast of densities, Mooncake and moving grids |

## Process

- A density type implements `density_value` (the scalar kernel of `f(y)`) and `density_array` (required, no default,
  #78) without the mask; the interface applies it.
- A density method with an `M` field prices through `density_integral_price` (Simpson, put, parity).
  `CosDensity` has its own method: the same Simpson sums in closed form (geometric series in `cos_density_strike_sums`,
  constants for every back-end), the derivatives in `S0` and `K` through the phase `δ` (#106).
- The grid of `FFTDensity` stays a constant for AD: the range, the lengths, the nodes, the check of the values and the index of the
  stencil are functions of the list of constants (#189, D-034).
- VibratoMonteCarlo consumes `density` (its FFT density will be removed in favour of this one, Vibrato#37).

## Outputs

`AbstractDensity` objects and density prices. Checked by `test/density_test.jl`, `types`, `enzyme`, `gpu`.

## Verify (Kaimon)

Setup: `using FinancialFFT, FinancialMonteCarlo`; `bs, und = BlackScholesProcess(0.2), Underlying(100.0, 0.0)`,
`f = density(bs, und, ZeroRate(0.01), CosDensityMethod(), 1.0)`.

| Check | Expect |
|:--|:--|
| `f(0.0) > 0`, `f(10.0)` | `true`, `0` (outside the range) |
| `run_tests()` with `test_args = ["density"]` | pass |
