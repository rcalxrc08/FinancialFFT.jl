# Stage 05: pricing methods

The method structs and their `pricer`s: Carr-Madan, Carr-Madan-Lewis, parameters from a tolerance, Lewis, COS, a
control variate on any of them; the pricing plans.

## Inputs

| Load | Why |
|:--|:--|
| `carrmadan.jl` | `CarrMadanMethod`, `FFTGrid`, `carr_madan_weights`, `carr_madan_damping`, the parts shared with the plans: `fft_nodes`, `carr_madan_exponent`, `carr_madan_price` |
| `carrmadan_lewis.jl` | `CarrMadanLewisMethod`, `lewis_denominator`, `carr_madan_lewis_weights`, `carr_madan_lewis_call`, `carr_madan_lewis_price` |
| `fft_parameters.jl` | `fixed_size` of the two methods with an FFT: truncation and aliasing bounds, `AliasingExponent`; `lewis_error_setup`, `lewis_aliasing_distance`, `truncation_frequency_bound` for Lewis |
| `lewis.jl` | `LewisMethod`, `QuadratureGrid`, its `fixed_size` and `quadrature_grid`, the `pricer` of every method with a tolerance, `lewis_nodes`, `lewis_exponent`, `lewis_price`, `lewis_coefficients`, `lewis_amplitudes_phases`, `lw_integrate` |
| `cos.jl` | `CosMethod`, `CosTerms`, `CosPlannedTerms` (the terms, tail and optima that a tolerance gives, and a plan keeps), `cos_range_and_terms` (the differentiated range, D-016) and `cos_bound_and_terms` (its constants), `cos_log_tail` (the `tail` of `CosMethod(N; tail)`), `fixed_size` (tails and `N` of `CosMethod(ε)`, the derivatives weighted in with `gradient_tolerance`: `cos_modulus_of` and `CosGradientModulus`, D-042), `cos_fixed_method` (the fixed form of `CosMethod(ε)` at given parameters), `cos_tails` (its range from the cost of the mirrored paths, D-030), `cos_payoff_envelope`, the range of each strike (`cos_payoff_length`, `cos_payoff_end`, D-023), the shared coefficients (`cos_density_coefficient`, `cos_series_re`, `cos_series_im`), `cos_put` (per mode: `cos_put_sum` on `cos_clenshaw_sums` in `SerialMode`, one option per strike sum, a smile through `clenshaw_exp_sums`; `cos_put_device` elsewhere, on the kernels of `src/03_utils/phased_cos_sum.jl` and `cos_payoff_sums.jl`) |
| `control_variate.jl` | `ControlVariate`, `control_reference`, `reference_price` (the closed forms), `ModelDifference`, `difference_size` (the size of a method for a difference), `difference_method` (with what the two models share), `difference_aliasing_distance`, `moment_bound_declared` (D-029) |
| `surface_batch.jl` | a surface in `CudaMode`, with every method but a `ControlVariate`: every maturity in the same two or three kernels, and one reverse rule (`surface_prices`, D-043, #92) |
| `plans.jl` | the plans of FinancialMonteCarlo (`init`, `solve`, `with_model`, `with_market`, `widen!`): `FixedGrid` (nodes, weights, FFT plans, the exponent of a `LevyProcess` shared by the maturities), `SizedMethods` (the sizes chosen from a tolerance, of any method, `kept_grid`, `covers`, `grid_union`, which grows with a margin, D-032), D-024 |
| `references/methods.md` | dispatch, quadratures, each method's design and measurements |
| `references/fft_utils.md` | the sum at the strikes, Clenshaw, payoff conversions |
| `references/gpu.md` | what runs on the device per back-end |
| `references/autodiff.md` | constants for AD, Enzyme limits |

## Process

- Four-argument `pricer` only; `mode` is a keyword of every public constructor and a positional field, so `with_mode`
  rebuilds the method.
- One `pricer` per method for options and smiles; no vectors of strikes or arrays of options.
- Grid parameters are constants for every back-end (`@non_differentiable` + `ignore_derivatives_mod`), except the range
  of `CosMethod`, which keeps its derivatives at constant Chernoff optima (#64, D-016): its frequencies and
  coefficients are not constants either.
- A `pricer` and its plan share their kernels (`lewis_price`, `carr_madan_price`, `carr_madan_lewis_price`): the prices of
  a plan are those of `pricer`, bit for bit. A new Lévy model shares its exponent `ψ₁` by its supertype, `LevyProcess`; that of the other
  models is evaluated at each maturity (D-039);
  a new method with a tolerance is planned by its supertype (#167, D-035); one with a given size and no `plan_structure` gets the default plan, which calls `pricer`.
- The pricers take a `FixedSize`; a tolerance becomes one in `fixed_size` only.
- `zygote_mwe.jl` here is untracked and git-excluded, not part of the package.

## Outputs

Prices in the float type of the inputs, smiles as vectors. Checked by `test/black_scholes_test.jl`,
`test/gradients_test.jl`, `test/fft_parameters_test.jl`, `test/control_variate_test.jl`, `test/other_models_test.jl`, `test/multiple_options_test.jl`,
`test/enzyme_test.jl`, `test/plans_test.jl`, `test/gpu_test.jl`.

## Verify (Kaimon)

Setup: `using FinancialFFT, FinancialMonteCarlo, FinancialToolbox`; `bs, und = BlackScholesProcess(0.2), Underlying(100.0, 0.0)`,
`r = ZeroRate(0.01)`, `opt = EuropeanOption(1.0, 100.0)`.

| Check | Expect |
|:--|:--|
| `pricer(bs, und, r, CosMethod(256), opt) - blsprice(100.0, 100.0, 0.01, 1.0, 0.2, 0.0)` | below 1e-10 |
| `@inferred pricer(bs, und, r, LewisMethod(400.0, 2^12), opt)` | `Float64` |
| `solve(init(LewisMethod(400.0, 2^12), bs, und, r), opt) == pricer(bs, und, r, LewisMethod(400.0, 2^12), opt)` | `true` |
| `run_tests()` with `test_args = ["black_scholes", "fft_parameters", "control_variate", "plans"]` | pass |
