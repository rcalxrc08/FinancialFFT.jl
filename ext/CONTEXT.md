# Extensions

One extension per AD back-end and for CUDA; the package loads and works without any of them.

## Inputs

| Load | Why |
|:--|:--|
| `FinancialFFTCUDAExt.jl` | `grid_sum` at a number on the device, with `zero_on_device` (declared in `src/03_utils/gridding.jl`), and `gridding_padded` without the loop of the host (#220) |
| `FinancialFFTDualNumbersExt.jl` | `brfft_mod` by components (one shared plan), hooks, `sincos_mod` |
| `FinancialFFTHyperDualNumbersExt.jl` | the same for hyper-duals |
| `FinancialFFTForwardDiffExt.jl` | one batched `brfft` with the partials along a new last dimension (nested duals recurse); `clenshaw_exp_sums_parts` of dual smiles at plain θ, the θ partials as one more coefficient partial (#128, D-021), and of dual points with plain coefficients (the delta of a COS smile) as two plain smiles (#155) |
| `FinancialFFTTaylorSeriesExt.jl` | `Taylor1`/`TaylorN`: components through one plan and buffers, `zero_promoted` and `gridding_zero` from values: the zero of the type has order 0, and the transform reads every coefficient by its position |
| `FinancialFFTReverseDiffExt.jl` | `brfft_mod` as a tape instruction with cached plans |
| `FinancialFFTMooncakeExt.jl` | `brfft_mod` primitive, zero-derivative rules of the constants (a loop over `FinancialFFT.CONSTANTS`, #166), `sqrt_mod` overlay for `Complex{<:Real}`, `phased_cos_sum`, `cos_payoff_sum` and `cos_smile_put` through `@from_rrule` (#107, #155, D-031), reverse rules of the CPU Clenshaw sums adding into the tangents (#111) |
| `FinancialFFTEnzymeCoreExt.jl` | the constants inactive (the same loop), batched forward/reverse rules for `brfft_mod` |
| `references/autodiff.md` | what each back-end needs and why |
| `references/fft_utils.md` | the FFT plans per back-end |
| `references/gpu.md` | the GPU limits per back-end |
| `references/dependencies.md` | compat floors and upstream workarounds |

## Process

- An extension adds methods to hooks and FFT functions; it never changes the meaning of a package method.
- `brfft_mod` takes a length or a `RealTransform` (`TransformLength`): both in every extension.
- Enzyme support only through EnzymeCore; new constant setup is a named function of the list in
  `src/01_hooks/constants.jl`, never a rule written here (#166).
- Upstream workarounds go to `references/dependencies.md` with the issue and version.

## Outputs

`Base.get_extension(FinancialFFT, :FinancialFFT<Dep>Ext) !== nothing` after `using <Dep>`. Checked by `gradients`,
`enzyme`, `types`, `gpu`.

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| `run_tests()` with `test_args = ["gradients", "enzyme", "constants"]` | pass (long: over 10 minutes each) |
