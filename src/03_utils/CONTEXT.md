# Stage 03: shared utilities

Grids and float types, the FFT functions, Clenshaw sums, the sum of the Carr-Madan methods at the strikes, payoff conversions.

## Inputs

| Load | Why |
|:--|:--|
| `types.jl` | `adapt_array`, `float_type`, `zero_promoted`, `to_float_type`, `scaled_tolerance` |
| `fft.jl` | `brfft_mod` of a length or of a `RealTransform` (the FFTW plans of one length, kept by a pricing plan), `brfft_adjoint` with its constant weights (`brfft_adjoint_weights`) and the `rrule` of `brfft_mod`, `mul_mod!` |
| `clenshaw.jl` | `clenshaw_trim`, `clenshaw_exp_sum`, `clenshaw_cos_sum` and their `rrule`s (`clenshaw_cos_sum_pullback` for the real series; the kernels `clenshaw_exp_sum_pullback!`, `clenshaw_cos_sum_pullback!` write or add the cotangents in place, the latter for Mooncake's rules, #111) |
| `clenshaw_smile.jl` | `clenshaw_exp_sums`: the sums of a whole CPU smile, `clenshaw_lanes` (4, D-019) strikes per loop (#118, D-017), and its `rrule`; `clenshaw_cos_sums` (a real series at many points, `clenshaw_cos_lanes` = 8, #123, D-020) and its `rrule` |
| `phased_cos_sum.jl` | `lazy_sums`, `lazy_total` (reductions without the array of the terms on the device, D-031), `phased_cos_sum` (Lewis smiles, constant frequencies) and its `rrule` (#107, Zygote and Mooncake through `@from_rrule`; `cotangent_like` moves a lazy cotangent to the device), `column_sums` |
| `cos_payoff_sums.jl` | the sums of `CosMethod` outside `SerialMode` besides `phased_cos_sum` (#155; Mooncake through `@from_rrule`): `cos_payoff_sum` (one option) and its `rrule`, `cos_total` (left on the device), the `rrule` of a whole smile, `cos_smile_put` of `cos.jl` (#160, D-031) |
| `gridding.jl` | the non-uniform FFT of the Carr-Madan methods (#165, D-036): `gridding_weight` (the coefficients), `gridding_padded` (the zeros of the longer transform, with its rule; a loop on the host, never `copyto!`, #220), `grid_sum` (at the strikes), `gridding_stencil`; `zero_on_device`, declared here for the list of constants, its method in the CUDA extension (#189) |
| `payoffs.jl` | `VanillaPayoff` and the other payoff unions, `call_to_put`, `option_from_put` |
| `references/fft_utils.md` | the FFT plans per back-end, float types and FFTA, Clenshaw and Reinsch, the sum at the strikes, payoff conversions |
| `references/autodiff.md` | which back-end overloads `brfft_mod` and `fft` |
| `references/gpu.md` | device arrays, no element-wise indexing |

## Process

- A change to `brfft_mod` or `fft` touches every AD extension: keep their methods in step.
- Clenshaw: keep Reinsch's form near θ = 0, π; the `rrule`s are for Zygote only (O(N²) without them). The CPU callers
  pass the coefficients through `clenshaw_trim` once per series (not per strike): the trailing terms below
  `floatmin / eps` are dropped (#96).
- The sum at the strikes with one gather only (its pullback is a scatter: device, every back-end), in `grid_sum_broadcast`; plain numbers of the host take a loop (`grid_sum`), which Enzyme differentiates and Zygote and
  Mooncake do not see.

## Outputs

Shared by stages 05 and 06. Checked by `test/types_test.jl` (float types, BigFloat via FFTA), `gradients`,
`multiple_options` (Clenshaw for smiles), `gpu`.

## Verify (Kaimon)

Setup: `using FinancialFFT`.

| Check | Expect |
|:--|:--|
| `FinancialFFT.float_type(1f0, 2)` | `Float32` |
| `run_tests()` with `test_args = ["types", "multiple_options"]` | pass |
