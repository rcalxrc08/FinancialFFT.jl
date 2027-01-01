# Testing

_The suites, the case tables, known failures._ (Layer 3 reference.)

- `test/runtests.jl` loads the shared `utils.jl` and `cases.jl`, runs `context.jl`, then `include`s `<suite>_test.jl` for
  every name in its `SUITES` list (or only those passed as `test_args`). A new suite file must be added to `SUITES`;
  other files in `test/` are not run. The testsets report only at the end, so `runtests.jl` logs `Running
  <suite>_test.jl` and `Finished <suite>_test.jl in N s` (flushed): a hung suite shows up by name in a local log or on
  CI.
- A full local run takes about 50 minutes (`gradients`, `enzyme` and `other_models` over 10 minutes each; #81 tracks the
  slow suite).
- `gpu_test.jl` is kept out of `SUITES` because CI has no GPU; for the same reason CUDA is not a test dependency, and
  `runtests.jl` adds it to the test environment only when the suite is selected.
- `cases.jl` (`METHOD_CASES`) declares, per method, the supported payoffs and the tolerance for each number type / AD
  back-end; `black_scholes` and `gradients` loop over it against `blsprice`/`blsbin` from FinancialToolbox.
  `other_models` compares the other methods with `LewisMethod` on Merton, Kou, VG, NIG and Heston (`model_cases`).
  `exponents` checks the exponent of each model and its derivatives (`PARAMETRIC_MODELS`), apart from `gradients` so that each fits in the memory maps of a process on the phone.
- Known failures are recorded as `Broken(toll)` (see `utils.jl`), which becomes `@test_broken`: the suite reports
  "Unexpected Pass" as soon as one starts working, so update `cases.jl` when fixing one.
- `aqua` runs `Aqua.test_all` (the one excluded ambiguity, `Base.broadcasted` of the vectorised characteristic exponent
  against `Dictionaries.DictionaryStyle`, is explained in `aqua_test.jl`); `types` also checks with `@inferred` that
  every pricer and density is type stable, and that prices keep the float type (BigFloat through FFTA).
- `fft_parameters` checks the tolerance-chosen grids and that the parameters are constants on every back-end.
- `constants` compares the list of constants for differentiation with the `@non_differentiable` marks and the rules of the
  extensions (#166): a function marked and not listed fails there.
- `plans` checks that a plan gives exactly the prices of `pricer` (`==`) for every method, model and payoff, and the
  same derivatives on every back-end (relative 1e-9), Enzyme without runtime activity (D-024). Heston on every given grid, from a week to 30
  years, with a damping that its moments cap; a method defined in the test, with a tolerance and a `fixed_size`, keeps its sizes in a plan as the others (#167); the COS range from kept optima against the whole search, for models near and far (D-028).
- Coverage (#78): `density_test.jl` reaches the broadcast kernel of `CosDensity` on the CPU (a range, a view, a
  matrix of points); the unused default `density_array` is gone. One-liners such as `plan_fft_mod!` for
  ComplexF64 and `mul_mod!` with an FFTW plan are run by the tests but inlined, so Codecov does not count them: with
  `--inline=no` they are counted (checked 2026-11-22); Mooncake does not precompile with `--inline=no`.
- Reference values: FinancialToolbox closed forms for Black–Scholes; `LewisMethod` for the other models.
