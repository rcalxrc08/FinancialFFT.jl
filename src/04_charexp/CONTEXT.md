# Stage 04: characteristic exponents

The characteristic exponent of every supported FinancialMonteCarlo process.

## Inputs

| Load | Why |
|:--|:--|
| `charexp.jl` | `characteristic_exponent_i(imv, process[, T])` (one argument) and `characteristic_exponent_vi` (a grid); for the seven models `exponent_constants`, `exponent_formula`, `value_and_partials`, through `exponent_at`, `exponent_lane`, `exponent_values` and their rules (D-039); the `Base.broadcasted` overload, its `rrule` |
| `references/charexp.md` | the imaginary-argument convention, the broadcast loop, Lévy vs Heston, open issues |
| `references/range.md` | a new process with semi-heavy tails also needs `exponential_moment_bound` |
| `references/autodiff.md` | `sqrt_mod`, hooks |

## Process

- A new process: `exponent_constants`, `exponent_formula` and `value_and_partials`, with its type in `LevyFormula` (or methods of `characteristic_exponent_i`/`_vi` with three
  arguments if not Lévy) and its formula in `EXPONENT_FORMULAS`; `exponential_moment_bound`; a row in `model_cases` and in `PARAMETRIC_MODELS` of the tests, which check
  the derivatives with every back-end; `docs/src/models.md`.
- `value_and_partials` has no branches and takes its functions from `BranchFreeMath`, or the loop over a grid does not vectorize. `numbers::Vararg{Any, N}`, never `numbers...`.
- In the formulas for one argument, complex `sqrt` through `sqrt_mod`; real functions of an imaginary input where possible.
- At a real argument (drift, range) no difference from 1 that loses digits in Float32: `log_one_minus`, `one_minus_sqrt` (D-033).
- `charexp_and_ders.jl` here is untracked and git-excluded WIP, not included by the module.

## Outputs

`ψ_i` for Black–Scholes, Merton, Kou, VG, NIG, Heston, `LogNormalMixture`. Checked by `test/other_models_test.jl` (against `LewisMethod`; the mixture against `blsprice`/`blsbin`)
and `test/black_scholes_test.jl`; the derivatives by `test/gradients_test.jl` and `test/enzyme_test.jl`.

## Verify (Kaimon)

Setup: `using FinancialFFT, FinancialMonteCarlo`; `bs = BlackScholesProcess(0.2)`.

| Check | Expect |
|:--|:--|
| `FinancialFFT.characteristic_exponent_i(1.0, bs)` | `0.02` (σ²/2: the drift correction is applied by the methods) |
| `run_tests()` with `test_args = ["other_models"]` | pass |
