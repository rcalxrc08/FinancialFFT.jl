# Stage 01: types and hooks

The method type hierarchy and the scalar hooks every kernel calls instead of `real`, `imag`, `exp`, `sincos`, `sqrt`.

## Inputs

| Load | Why |
|:--|:--|
| `abstracts.jl` | the sizing of a method, `Sizing`: `Tolerance` or a `FixedSize`; `AbstractIntegrationMethod`, `AbstractFFTMethod`, `AbstractIntegralMethod`, `AbstractDensityMethod`, with the sizing as parameter; `fixed_size` (#167, D-035) |
| `mods.jl` | `exp_or_zero`, `sincos_mod`, `sqrt_mod`; `exp_lane`, `sincos_lane`, `cos_lane`, `exp_mod` for the elements of an array (D-039); `v_value_mod` (FinancialToolbox's `innermost_value`, the identity on IEEE floats, #145), `ignore_derivatives_mod` |
| `checks.jl` | `check_domain` and one `@non_differentiable` validation per constructor (`check_fft_grid`, `check_lewis`, …, `check_tolerance` for every tolerance) |
| `constants.jl` | `CONSTANTS`, the constants for differentiation of every stage, from which the Enzyme and Mooncake extensions define their rules, and what each back-end leaves out (#166, D-027); included last |
| `references/autodiff.md` | which extension overloads which hook and why |
| `references/conventions.md` | before adding a hook |

## Process

- A hook has a generic method here and specific methods in the extensions (zero-derivative primitive for Mooncake,
  inactive for Enzyme, component-wise for duals and series).
- `sqrt_mod` exists because Mooncake cannot differentiate Base's complex `sqrt`; `sincos_mod` because DualNumbers and
  HyperDualNumbers have no `sincos`.
- `exp_or_zero` (and `exp_mod`, which uses it) is zero where `Re x < log(floatmin) / 2`: subnormals cost the CPU tens of
  normal operations in every later kernel (#96, D-012). Generic, no extension method: the test is on `v_value_mod`.
- `exp_lane` and `sincos_lane` take the branch-free functions of FinancialToolbox for Float32, Float64 and the dual numbers of them, so a broadcast vectorizes; for a single
  number those of Base are faster, so a scalar path keeps `exp_or_zero` and `sincos_mod`. `sincos_lane` is `(0, 0)` above `sincos_max`, where that of FinancialToolbox is `NaN`.
- Constructors validate through one function each from `checks.jl` (`DomainError` with the value), marked
  `@non_differentiable` and called without `@ignore_derivatives`: its closure costs ~11 μs per block under Zygote
  (FinancialMonteCarlo#80). `@assert` only for internal invariants.

- A new constant for differentiation, in any stage: `@non_differentiable` next to the function, its name in `CONSTANTS`,
  and in `NOT_ENZYME` or `NOT_MOONCAKE`, with the reason, where the back-end must not have a rule.

## Outputs

The hooks, used by every later stage. Checked by every suite through the back-ends (`gradients`, `enzyme`, `types`).

## Verify (Kaimon)

Setup: `using FinancialFFT`.

| Check | Expect |
|:--|:--|
| `FinancialFFT.v_value_mod(1.5)`, `FinancialFFT.sqrt_mod(4.0)` | `1.5`, `2.0` |
| `FinancialFFT.exp_or_zero(-50f0)`, `FinancialFFT.exp_or_zero(-40f0)` | `0f0`, `exp(-40f0)` |
| `LewisMethod(100.0, 2)` | throws `DomainError` (value 2) |
| `run_tests()` with `test_args = ["types", "constants"]` | pass |
