# Automatic differentiation

_The hooks, what each back-end needs, the upstream issues._ (Layer 3 reference; GPU-specific limits in `gpu.md`.)

## Hooks (`src/01_hooks/mods.jl`)

- The core code calls the scalar hooks of `mods.jl` (`exp_mod`, `sincos_mod`, `sqrt_mod`, `v_value_mod`,
  `ignore_derivatives_mod`), `zero_promoted` and `adapt_array` (`src/03_utils/types.jl`) instead of the functions of
  Base and arrays directly; use them when editing numeric kernels. `real`, `imag` and `conj` are called directly: every
  back-end has them (HyperDualNumbers since 4.1.0, JuliaDiff/HyperDualNumbers.jl#43, which removed the `real_mod`,
  `imag_mod` and `conj_mod` hooks).
- Non-differentiable setup (grids, ranges, pattern vectors, checks) is a named function marked
  `ChainRulesCore.@non_differentiable` and called without a closure (D-013, #98): a `@ignore_derivatives` block costs
  Zygote ~2.4 μs (0.7.20; nothing measurable with 0.7.25) for the closure it traces. No block is left in the package (#189, D-034).
  ReverseDiff, Mooncake and Enzyme ignore the mark, as they do the macro: wrap quantities that must stay constants (truncation
  ranges, grid bounds) in `ignore_derivatives_mod` inside the marked function (`density_range`),
  or they become tracked and break integer conversions. That hook takes the value through `v_value_mod`, which is
  FinancialToolbox's `PrimalValues.innermost_value` (dual numbers, Taylor series, tracked reals, nested ones included;
  the identity on IEEE floats, #145), and is a zero-derivative primitive in the Mooncake extension (on IEEE floats and, since #106, on arrays of them: on
  the GPU Mooncake differentiated the broadcast of the hook as the identity); the mark is still needed for Zygote, and
  keeps it from tracing the computation: outside a marked function Zygote differentiates the hook on a scalar as the
  identity (a single CosDensity option lost the put in its derivative in S0, #106).
  `v_value_mod` alone is the identity for Mooncake on floats: a constant that must not move under Mooncake goes through
  `ignore_derivatives_mod` (the ranges of `CosDensity` and `CosMethod`: through `v_value_mod` their Mooncake gradients
  were 1e-8 and 2e-8 off, #106, #108). `v_value_mod` stays where only the value is read (a test, an integer).
- One list, `CONSTANTS` in `src/01_hooks/constants.jl`, says what is a constant (#166, D-027): the Enzyme and Mooncake extensions define their
  rules in a loop over it, and the exceptions of each back-end are next to it with their reason. ChainRules reads the
  `@non_differentiable` next to each function, and the suite `constants` compares the two.
- The range of `CosMethod` is not a constant (#64, D-016): the optima `s*` of its Chernoff bound go through
  `ignore_derivatives_mod` (`chernoff_optimum_constant`, a zero-derivative primitive for Mooncake, inactive for Enzyme,
  like `cos_bound_and_terms`), and the ends `t(s*; θ)`, the frequencies and the coefficients carry derivatives
  on every back-end. The range of a strike moves with S0 and K too (D-023): they enter the points of the series only. Its derivatives are those of the price as computed, also where the series has not converged.
- A constant subtracted from the quantity it is the value of (`x - value(x)`, to carry the derivative of `x` alone):
  compute the value inside the constant function from the inputs, not by passing `x` in. Enzyme on Julia 1.11 took
  the result of an inactive function returning its (scalar) argument for the argument itself, so `x - value(x)` had
  no derivative (`log_moneyness_value` of the `CosDensityMethod` price, single options, #106; CI only).
- A variable assigned both inside a closure of `@ignore_derivatives` and outside it is boxed (`Core.Box`) and hides
  every type after it: one more reason for a named function.

## Number types (extensions)

- DualNumbers, HyperDualNumbers, ForwardDiff, TaylorSeries supply `brfft_mod` overloads so AD works through the FFT;
  the value of their numbers (the range computation) comes from FinancialToolbox's `innermost_value`, so they define no
  `v_value_mod` of their own any more (#145). The ForwardDiff `brfft_mod` uses only
  broadcasts and one batched `brfft` with the components along a new last dimension (nested duals of a Hessian recurse
  into it, one dimension per level).
- TaylorSeries covers `Taylor1` and `TaylorN`, for which there is no `cis` below TaylorSeries 0.23.4 (JuliaDiff/TaylorSeries.jl#445): the kernels
  fold phases into a complex `exp` instead. Its element type says neither the order nor the `JetSpace`, so build
  constants from a value, with `zero(x)`, not from a type; the zero of a common type comes from `zero_promoted(x...)`,
  which the extension builds from the values for series. Series of an explicit `JetSpace` (TaylorSeries 0.23) go
  through every method (checked on the TaylorN cases of `black_scholes`), but FinancialToolbox's TaylorSeries extension,
  the reference of the tests, builds its polynomials in the default space and fails on them (FinancialToolbox.jl#91):
  the tests keep the global space, `variables!(…; nowarn = true)` against its warning (#51), `set_variables` before 0.23.
- DualNumbers and HyperDualNumbers have no `sincos`, hence `sincos_mod`, overloaded with one `sincos` of the value.

## ReverseDiff

- `brfft_mod` recorded as one tape instruction with a `brfft_adjoint` pullback; needs ReverseDiff ≥
  1.18 (1.17 overflows the stack materializing complex broadcasts of tracked values), and PatternVectors ≥ 0.1.4
  (broadcast style conflict with `TrackedStyle`).
- ReverseDiff cannot broadcast a function that captures tracked values: pass them as broadcast arguments, or use `map`.

## Mooncake (0.5)

- `brfft_mod` is a primitive with `frule!!`/`rrule!!` (Mooncake cannot differentiate the FFTW plan);
  the constants (`CONSTANTS`, #166) are zero-derivative primitives for any arguments, `v_value_mod` excepted (the identity on IEEE floats,
  inlined). An output must not share an array with an argument (Mooncake's `@zero_derivative`).
- Broadcasts over CPU arrays without a rule of ours go through Mooncake's reverse mode one element at a time
  (chalk-lab/Mooncake.jl#1375, open: 3-26x slower than Zygote on cheap kernels); the Clenshaw sums and `brfft_mod`
  have rules. Re-time the Mooncake gradients when it is fixed.
- Mooncake fails on type-unstable code with small `Union` return types (e.g. `Union{Float16, Float64}`): keep pricing
  paths type stable.
- It cannot differentiate the complex `sqrt` of Base (it bitcasts): use `sqrt_mod`, overlaid in the extension for
  `Complex{<:Real}`, not only IEEE floats, since Mooncake over ForwardDiff (FinancialCalibrator's nested implicit
  derivatives) meets `Complex{<:Dual}` there (FinancialCalibrator.jl#41, released in 0.6.3).
- The Clenshaw sums of the CPU (`clenshaw_exp_sum`, `clenshaw_cos_sum` on `Vector`s) are reverse-mode primitives
  (#111): their `rrule!!` runs the O(N) kernels of the ChainRules pullbacks (`clenshaw_exp_sum_pullback!`,
  `clenshaw_cos_sum_pullback!`), adding into the tangents of the coefficients. Derived by Mooncake, the recurrence
  pushed every term of every strike on its stacks; through `@from_rrule`, the pullback allocated two arrays of N per
  strike. Gradient of the sum of a 101-strike smile, 2026-12-14 (Julia 1.13.4, Mooncake 0.5.74, laptop, best of two
  fresh processes): VG `LewisMethod(100.0, 4001)` 11.0 → 3.0 ms (3.4 ms through `@from_rrule`, 6x the bytes),
  Heston `CosMethod(1024)` 5.1 → 2.6 ms, Heston `CosMethod(1e-6)` 1.31 → 1.00 ms; same bytes as before, gradients
  as close to ForwardDiff (5e-15 to 8e-15). FinancialCalibrator's DAX loss (99 quotes, its `bench.jl`, best of two):
  gradient VG 18.5 → 11.5 ms, Heston 21.7 → 18.4 ms; Jacobian of `vol_errors` VG 2.23 → 1.36 s, Heston 2.33 →
  2.05 s. Forward mode keeps Mooncake's derivative of the loops.

## Zygote

- ChainRules rules: `brfft_mod` (AbstractFFTs' rule builds its weights on the CPU), the Clenshaw sums (#47), the
  vectorised characteristic exponent (#77).
- The exponent of a grid has a rule from its closed-form derivatives, for every model (D-039, `charexp.md`): Zygote is 10 times slower on a broadcast of a kernel of complex
  numbers. Mooncake takes the same rule, ForwardDiff and Enzyme the same derivatives at each node; no runtime activity for Enzyme.
- PatternVectors ≥ 0.1.6 does `dot` with broadcasts (0.1.7 without ambiguities with ReverseDiff); ≥ 0.1.8 unthunks the
  deferred cotangents of Zygote ≥ 0.7.17, which made the cotangent of `sum` a host `Vector` and broke every Zygote GPU
  gradient but Lewis (#87, PatternVectors#19); the tests require Zygote 0.7.19 (below). The compat is 0.1.9 (also the
  constructor error out of line, without which Enzyme ≥ 0.13.219 aborted, EnzymeAD/Enzyme.jl#4053, #86).
- Traps found while profiling FinancialCalibrator (Zygote 0.7.18): `oftype` has an uninferred pullback
  below 0.7.20 (FluxML/Zygote.jl#1751: use `promote`/`convert` there). Fixed in Zygote 0.7.19 (2026-11-22): `gradient`/`pullback`
  compiled for `f::Function` (#1752), every closure capture tracing `Core._typeof_captured_variable` (#1753), the
  `Vector{Any}` stacks of branch-only code (#1754; FinancialFFT's `pricer` has 7 branches on the Lewis path). Measured
  2026-11-22 (fresh processes): a ternary on a flag 18-21 μs → 2.8-2.9 μs, a select 4.5-4.6 → 3.2-3.4 μs; a constructor
  with one `@non_differentiable` validation as cheap as one without (5.3-5.7 μs), five `@ignore_derivatives` blocks
  still ~2.5 μs each (FinancialMonteCarlo#85).

## Enzyme (#62, `ext/FinancialFFTEnzymeCoreExt.jl`)

- **No `copyto!(similar(...), c)` with an active `c`: a loop.** In forward mode Enzyme does not keep the tangent of `c` alive until the copy, and a garbage collection frees it: a wrong derivative, without an error (#220, EnzymeAD/Enzyme.jl#4517, open on 2027-01-02,
  Enzyme 0.13.247). It was in `gridding_padded` until 0.11.14. A test that fails once and passes when it runs again is the sign of it: read the error before running CI again. How to reproduce it: `ad-backends/Enzyme.md`.

- With `set_runtime_activity` an array constant only at run time comes to a rule as `Duplicated` with itself as its shadow: `constant_lane` tests for it. Until 0.11.12 the reverse rule of `brfft_mod`
  added the adjoint to it, that is to the data of the caller (2026-12-28). A new rule on an array needs the same test.
- Supported on the CPU, every method and density, forward and reverse (suite `enzyme`, which loads Enzyme itself;
  tolerance `enzyme` in `cases.jl`), through an extension on EnzymeCore, never through Enzyme-specific core code.
- The extension marks inactive the functions of `CONSTANTS` but `NOT_ENZYME` (#166): the hooks (`ignore_derivatives_mod`
  has an array method for it: Enzyme cannot prove a broadcast of the hook over an active array constant) and the setup
  functions. It gives forward and reverse rules (batched) for `brfft_mod`. Keep constant setup in named functions that
  the list can name.
- Mark inactive only a function whose result is not stored next to active data: a constant array kept in a struct with
  active fields (the frequencies of `CosDensity`) makes Enzyme throw `EnzymeRuntimeActivityError`. Such a function stays
  active (`cos_density_frequencies`); `cos_frequencies` of the COS pricer, which stores nothing, is inactive (D-014), and so are
  `lewis_nodes` and `fft_nodes` since 0.11.4 (D-024): the kernels take the nodes, the weights and the exponent as separate arguments.
- `exp_mod` has forward and reverse rules: one `exp` and one `sincos` per node, as ForwardDiff, where Enzyme's own rules
  call `exp`, `cos` and `sin` (D-014). The Clenshaw loops are `@inbounds`: Enzyme differentiates every bounds check. A
  reverse rule for `clenshaw_exp_sum` from its ChainRules pullback was slower than Enzyme's own adjoint of the loop
  (two coefficient arrays allocated per strike), and was dropped.
- Enzyme against ForwardDiff (D-014): forward mode wins on smiles, reverse mode loses below about 5 parameters, where a
  reverse pass (2-3 prices) costs more than the half price per parameter of ForwardDiff; it wins with many inputs
  (FinancialCalibrator: the gradient of the calibrated parameters in the quotes).
- Enzyme fails on float ranges even of constants (TwicePrecision bit masks, EnzymeAD/Enzyme.jl#4016): the grids are
  comprehension vectors (`k * dx`, `k / M`, rounded as the ranges were; the COS nodes `k * π / (b - a)` too since
  FinancialCalibrator.jl#41, where `(0:N) * (π / bma)` stopped `calibrate` with Enzyme on Heston with
  `EnzymeNoDerivativeError` in `floatrange`).
- In `Float32`, Enzyme up to 0.13.221 was wrong without an error on every method with a complex `sqrt` or `inv`
  (Heston): it mapped `sqrt`/`inv` of `ComplexF32` to intrinsics with a zero derivative (EnzymeAD/Enzyme.jl#4108).
  0.13.222 fixed it; the test environment requires it, and `test/enzyme_test.jl` checks Float32 Heston on COS and Lewis
  in both modes (2026-12-18).
- It also fails on `map` over a constant array storing active values (`density_values` of a `CosDensity` on the CPU
  computes all the points in the Clenshaw lanes, `density_array_points`, #123; the `Base.broadcastable` of densities it
  once relied on was removed as unused, #140), on splatted
  calls `x -> f(x...)` and on payoff types chosen at run time (the suite's `enzyme_bs_pricer`).
- Models on a dividend curve (`Underlying(S0, curve)`, what FinancialCalibrator's `adapter`
  builds) need `set_runtime_activity` in reverse mode: the curve holds `Vector`s next to the active parameters
  (rcalxrc08/FinancialMonteCarlo.jl#79, Enzyme 0.13.221; the tests use scalar dividends).
