# Stage 04: characteristic exponents

The characteristic exponent of every supported FinancialMonteCarlo process.

## Inputs

| Load | Why |
|:--|:--|
| `charexp.jl` | `characteristic_exponent_i(imv, process[, T])`, `characteristic_exponent_vi` (Lévy: `T` inside the broadcast; `LogNormalMixture`: one broadcast per component, then their sum; Heston: `heston_exponent_values`, one broadcast of `heston_exponent`, with a rule from the closed-form partials, D-031), `HestonGridValues`/`heston_grid_values`/`maturity_exponent` (the part of Heston's exponent that the maturities of a plan share, with a rule of its own for Zygote, D-028), the `Base.broadcasted` overload, its `rrule` |
| `references/charexp.md` | the imaginary-argument convention, the broadcast loop, Lévy vs Heston, open issues |
| `references/range.md` | a new process with semi-heavy tails also needs `exponential_moment_bound` |
| `references/autodiff.md` | `sqrt_mod`, hooks |

## Process

- A new process: `characteristic_exponent_i`/`_vi` (three-argument if not Lévy), `exponential_moment_bound`, a row in
  `model_cases` of the tests, `docs/src/models.md`.
- Complex `sqrt` through `sqrt_mod`; real functions of an imaginary input where possible.
- At a real argument (drift, range) no difference from 1 that loses digits in Float32: `log_one_minus`, `one_minus_sqrt` (D-033).
- `charexp_and_ders.jl` here is untracked and git-excluded WIP, not included by the module.

## Outputs

`ψ_i` for Black–Scholes, Merton, Kou, VG, NIG, Heston, `LogNormalMixture`. Checked by `test/other_models_test.jl` (against `LewisMethod`; the mixture against `blsprice`/`blsbin`)
and `test/black_scholes_test.jl`.

## Verify (Kaimon)

Setup: `using FinancialFFT, FinancialMonteCarlo`; `bs = BlackScholesProcess(0.2)`.

| Check | Expect |
|:--|:--|
| `FinancialFFT.characteristic_exponent_i(1.0, bs)` | `0.02` (σ²/2: the drift correction is applied by the methods) |
| `run_tests()` with `test_args = ["other_models"]` | pass |
