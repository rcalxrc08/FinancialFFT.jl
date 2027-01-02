# Tests and CI

The suites, how to select them, what CI runs.

## Inputs

| Load | Why |
|:--|:--|
| `runtests.jl` | `SUITES`, selection by `test_args`, per-suite logging, CUDA added only for `gpu` |
| `utils.jl` | `Broken(toll)` and helpers |
| `cases.jl` | `METHOD_CASES` (payoffs and tolerances per method and back-end), `model_cases`, `mooncake_gpu` |
| `extrema_computation_test.jl` | the Chernoff range |
| `fft_parameters_test.jl` | grids from a tolerance; parameters constant on every back-end |
| `control_variate_test.jl` | `ControlVariate` (#99): tolerances on every model and on random ones, no declared moment, every method, given references |
| `plans_test.jl` | the pricing plans (`init`, `solve`, …): the prices and derivatives of `pricer` on every method and back-end, the sizes from a tolerance, of a method of a user too (#167), threads |
| `black_scholes_test.jl` | every method against FinancialToolbox |
| `gradients_test.jl` | every back-end against the closed-form Greeks |
| `enzyme_test.jl` | Enzyme forward and reverse (loads Enzyme itself) |
| `constants_test.jl` | the list of constants for differentiation against the `@non_differentiable` marks and the rules of Enzyme and Mooncake (#166) |
| `other_models_test.jl` | Merton, Kou, VG, NIG, Heston against `LewisMethod` |
| `exponents_test.jl` | the seven models (`PARAMETRIC_MODELS`): prices in Float32 and Float64 against BigFloat, derivatives in every parameter and the maturity with every back-end but Enzyme (D-039) |
| `multiple_options_test.jl` | smiles |
| `density_test.jl` | densities and their prices |
| `spectral_test.jl` | the Dual Spectral Theorem: `Taylor1` through `LewisMethod`, the identities of `d`, `r`, `S0` (#49) |
| `types_test.jl` | `@inferred`, float types, BigFloat |
| `aqua_test.jl` | Aqua, the one excluded ambiguity |
| `gpu_test.jl` | `CudaMode`, opt-in (`test_args = ["gpu"]`) |
| `context.jl` | the context layers follow the code (run before the suites) |
| `references/testing.md` | the case tables, `Broken`, durations |
| `references/workflows.md` | commands, CI matrix |

## Process

- A new suite file is added to `SUITES` and to one line of `suites` in `.github/workflows/CI.yml` (a job per line, in parallel; `context.jl` checks it); a known failure is a `Broken(toll)` in `cases.jl` (it reports "Unexpected Pass"
  when fixed).
- Select suites with `test_args` in the fast loop; the full suite takes ~50 minutes locally.
- Coverage through the public API only (#140): tests reach code through `pricer`, `density`, `density_values` and
  `f(y)`, not by calling internals, so that uncovered code shows dead code. Exception: the suite `constants` calls the Enzyme
  `inactive` rules, which Enzyme only looks up (#166). Uncovered but live: code folded at compile time, GPU-only methods, and rules Mooncake compiles into its own closures.

## Outputs

A green `Pkg.test()`; `context.jl` green whenever a file is added, moved or renamed.

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| `run_tests()` summary | pass; reports the Julia of `kaimon.toml` |
| `include("test/context.jl")` | pass |
