# FinancialFFT.jl release notes

## Unreleased

- **A surface on the GPU is priced in one go (#92).** Every maturity is in the same kernels, with every method but a `ControlVariate`, and the gradient has one rule for the whole surface. On the GPU of a laptop, in `Float32`, with Heston: a surface of 1920 quotes with `CosMethod` takes 0.46 ms, it was 18.6 ms, and its Zygote gradient 2.1 ms,
  it was 79 ms; 99 quotes with `CarrMadanMethod` 0.19 ms, it was 10 to 13 ms. The CPU is as before.
- **The derivatives meet `gradient_tolerance` (#173).** `CosMethod(ε; gradient_tolerance)` guessed how fast the truncation range moves with the parameters, and for a Kou model with rare jumps the derivatives erred by up to 9.9 times the tolerance.
  It now computes it, for every model. The number of terms stays about the same; choosing it takes 1.4 to 2.7 times longer (10 to 110 μs), once in a pricing plan.
- `pricer` takes a surface with the same code as a pricing plan.
- Loading CUDA.jl next to the package does not change `CUDA.allowscalar` any more: it is a setting of yours.

## 0.11.15 (2027-01-02)

- **Right gradients of the Carr–Madan methods with the forward mode of Enzyme (#220).** A gradient of `CarrMadanMethod` or `CarrMadanLewisMethod` could be wrong, without an error, when the garbage collector ran at the wrong moment. It was rare, and the earlier versions have it too. Reverse mode, the other methods and the other differentiation packages were right.
- ForwardDiff gradients of the same methods are about 15% faster. The prices do not change.

## 0.11.14 (2027-01-02)

- **Prices and derivatives are faster in every model (#182).** The characteristic exponents are evaluated without branches, so the loops over a grid vectorize. With a given size a price takes 1.1 to 4.6 times less, in `Float32` most of all, and a ForwardDiff gradient 1.04 to 3.2 times less. On a GPU, Zygote gradients are 1.2 to 1.7 times faster.
- **Every differentiation package takes the derivatives of the exponent from one closed form**, for the seven models: Zygote, Mooncake, Enzyme and ForwardDiff.
- **A tolerance costs less to choose (#112).** A smile with `CosMethod(1e-5)` is priced 1.5 to 3.6 times faster, with the same number of terms as before.
- **A new model needs one function**, `characteristic_exponent_i`; `characteristic_exponent_vi` is not needed any more (#211).
- **Zygote works in `Float32` with the Carr–Madan methods** for one option (#215).
- **New documentation:** start from a tolerance, one guide for each question, the theory on pages of its own.

Known: the gradient of a smile in Black–Scholes with Mooncake takes a third more memory, and can take 8 to 13% longer with the Carr–Madan methods (#216).

Needs FinancialToolbox 0.8.17.

## 0.11.13 (2026-12-29)

- `CarrMadanMethod` and `CarrMadanLewisMethod` sum at the strikes themselves, with a non-uniform FFT, in place of an interpolation between the points of the FFT (#165). The interpolation error is gone: the methods with a
  tolerance need smaller grids and take 0.15 to 0.72 of the time (13 Heston strikes: 0.22 ms, it was 1.13 ms). With a fixed grid, `CarrMadanMethod(A, Npow)`, the prices change within their old error and a
  smile takes up to 1.6 times the time: prefer a tolerance, `CarrMadanMethod(ε)`.
- The derivatives of Heston are faster with Mooncake, ForwardDiff and Enzyme, which take the partials of the characteristic exponent from one closed form, as Zygote did (#205): the gradient of a calibration loss on 99 quotes
  takes 0.80 of the time with ForwardDiff, 0.71 with Mooncake and Enzyme in reverse mode, 0.91 with Enzyme in forward mode. The prices do not change.
- With `set_runtime_activity`, the Enzyme rules handle the arrays that are constant only at run time.

## 0.11.12 (2026-12-28)

- `LogNormalMixture` works with every method (#82): options, binaries, smiles, surfaces and densities, on the CPU and the GPU, with every AD backend.
- Internal: one type for the tolerance of every method, `FinancialFFT.Tolerance`, in place of `QuadratureTolerance`, `FFTTolerance` and `CosTolerance`, and the sizing of a method as the parameter of its supertype (#167). A method of
  your own with a tolerance is a subtype, `FinancialFFT.AbstractIntegralMethod{S}`, with a method for `FinancialFFT.fixed_size`: the pricing plans keep its sizes as those of the others. The prices and the derivatives do not change (the derivative of `CosMethod(ε)` in the rate moves by the last digits, with Enzyme in reverse mode).
- `CosDensityMethod` and `FFTDensityInverter` hold their parameters in a `grid` field as the other methods: `method.N` and `method.M` are now `method.grid.N` and `method.grid.M`. The constructors do not change.
- HyperDualNumbers 5 is supported, next to 4.2.
- The reverse rules of the Clenshaw sums, that Zygote and Mooncake use for a smile, check the bounds once and not at every term: 10-15% less time for the rule of a complex sum in Float32, the same in Float64. Same derivatives.
- `ControlVariate(CarrMadanMethod(ε))` works with hyper-dual numbers in the model. It was a `MethodError`.

## 0.11.11 (2026-12-28)

- Julia 1.11 or later: Julia 1.10 is no longer supported.
- `FinancialMonteCarlo.widen!` on the plan of a tolerance grows the sizes with a small margin (#185). Without it a calibration could start again after a change of its parameters by a rounding, since 0.11.9 mostly
  with `CosMethod(ε)`, where the range follows the parameters. The tolerance is met as before.
- NIG in Float32 with `CosMethod(ε)` no longer throws a `DomainError` where `σ` is small next to `θ`, and the Float32 prices of Variance Gamma and NIG are more accurate, 2 to 7 times on a smile with `κ = 0.01` and `CosMethod` or `CarrMadanMethod`: the drift had an error of
  `eps / κ`. Float64 prices change by rounding only.

## 0.11.10 (2026-12-26)

- Zygote gradients of Heston prices are faster (#160). On the GPU a smile of 101 strikes with `CosMethod` takes 1.9-2.4 ms in place of 6.9-8.0 ms (Float32, MX150), with `LewisMethod(400, 4001)`
  2.0 in place of 5.2: 32 and 47 kernels in place of 133 and 118. On the CPU they take 0.5-0.85 of the time and about a third of the memory. Mooncake on the GPU is
  faster too, 2.8 in place of 4.7 ms with `CosMethod(256)`. Same prices and derivatives, up to rounding.
- Zygote on the GPU in Float32 works again with `CarrMadanLewisMethod`, and with the binaries of `LewisMethod`: a kernel did not compile.

## 0.11.9 (2026-12-26)

- `CosMethod(ε)` chooses a shorter range and needs 15-35% fewer terms, within the same tolerance (#174). A path outside the range costs the difference between its
  payoff and that of its mirror image in the range, not the strike. The prices move within `ε`. Choosing takes a little longer, so the gain is in the
  prices that reuse a choice: `FinancialFFT.cos_fixed_method`, the pricing plans, many strikes. With a `gradient_tolerance` the range takes the derivatives into account.
- `CosMethod(N; tail)` takes a pair too, `tail = (lower, upper)`, and `FinancialFFT.cos_fixed_method` returns one.
- `ControlVariate(method; reference = nothing)` (#99): any pricing method on the difference between the model and Black–Scholes, whose closed
  form is added back. `ControlVariate(LewisMethod(ε))` needs 0.3-0.5 of the terms of `CosMethod(ε)`, `ControlVariate(CarrMadanMethod(ε))` an FFT
  2-16 times shorter than `CarrMadanMethod(ε)`. The step comes from `FinancialFFT.exponential_moment_bound`; for a model that does not declare it
  `LewisMethod(ε)` keeps the step that is safe for every model. Nothing changes for the other methods. A one-off price is usually slower
  than with `CosMethod(ε)`, because choosing the nodes costs more than the fewer terms save: use it with a pricing plan, which chooses them once. New dependency: FinancialClosedForms.jl.

## 0.11.8 (2026-12-26)

- Pricing plans of Heston on a given grid (`LewisMethod(A, N)`, `CarrMadanMethod(A, Npow)`, `CarrMadanLewisMethod(A, Npow)`): the part of its exponent that
  does not depend on the maturity is computed once. Nine maturities are priced 1.6-2.8x faster, their ForwardDiff gradients 1.2-1.8x, and 1.5-1.9x
  with Zygote, Mooncake and Enzyme (Lewis, one set of parameters). `pricer` is up to 1.2x faster too: `exp(-γT)` is not computed where it is below rounding. Heston prices change by rounding only.
- Pricing plans of `CosMethod(ε)`: the truncation range at new parameters is searched from the one of the first price, in half the evaluations. Nine maturities
  1.3-1.5x faster in Variance Gamma, NIG and Merton, 1.06-1.2x in Kou and Heston.
- Mooncake gradients of the methods that choose their grid from a tolerance: `CarrMadanMethod(ε)` and `CarrMadanLewisMethod(ε)` 6-8x faster, `LewisMethod(ε)`
  about 1.5x (Heston, a smile of 11 strikes; #166). Mooncake differentiated the choice of the grid and dropped the result. Same derivatives.
- The constants for differentiation are one list, from which the rules for Enzyme and Mooncake are defined (#166). `FinancialFFT.cos_fixed_method` is now a
  constant for them too, as it was for Zygote.
- FinancialMonteCarlo 0.13 is required. A Lévy model of your own is a `<: FinancialMonteCarlo.LevyProcess`, without the number type in braces.

## 0.11.7 (2026-12-25)

- A new Lévy model says so with its supertype, `FinancialMonteCarlo.LevyProcess` (FinancialMonteCarlo.jl#145): its exponent for a unit of time is then
  multiplied by the maturity, and a pricing plan shares it among the maturities, which only the five built-in models had. A model with another supertype and
  no exponent at a maturity `T` is now a `MethodError`; it was priced as a Lévy process. Needs FinancialMonteCarlo 0.12.4.

## 0.11.6 (2026-12-24)

- `CosMethod` in `Float32` with dual numbers: 0.11.5 could give a wrong range, or `NaN`, where the slope that moves the optimum of its bound is only rounding
  (#168; 8 of 5000 random Heston models were off by more than 1%, up to 1.6 times the width of the range). A price with ForwardDiff's numbers was then not that of the floats.
  The optimum stays constant there, as in 0.11.4. `Float64` is unchanged.

## 0.11.5 (2026-12-23)

- `CosMethod`: the second derivatives were wrong where the series has not converged, without an error. Its range follows the
  parameters, and the optimum of the bound that gives the range was held constant: exact for the first derivatives, not for the second ones. The implicit
  sensitivities of a calibration use them (FinancialCalibrator.jl#88: NIG with `CosMethod(256)` on DAX was off by about 100%,
  with `CosMethod(1e-4)` by 1.2%; now 2e-5 and 1e-7). Prices are the same bit for bit, first derivatives to rounding; a ForwardDiff gradient takes up to 5% longer
  (NIG with 64 terms 5-16%). It needs one level of dual numbers: a second derivative made of two reverse modes on
  floats keeps the constant optimum.
- `NormalInverseGaussianProcess` with `CosMethod` under Mooncake over ForwardDiff: it failed on the complex square root.

## 0.11.4 (2026-12-23)

- Pricing plans (FinancialMonteCarlo.jl#94): `plan = init(method, model, underlying, zero_rate)`, `solve(plan, payoff)`,
  `with_model(plan, model)`. The same prices as `pricer`, with the work that the payoffs share done once: for a given
  grid, the characteristic exponent of a Lévy model (nine maturities 1.4-2.8x faster, their gradients 1.2-2x); for a tolerance, the choice of the
  grid (2.3-3.2x for `CosMethod(1e-6)`, 9-19x for `CarrMadanMethod(1e-4)`, but for Variance Gamma, whose series is long); and
  the FFTW plans. Every AD back-end goes through them. `FinancialMonteCarlo.widen!(plan, payoff)` checks the sizes at the
  parameters of the plan and grows them.
- `CosMethod(ε)`: a number of terms too large for an `Int` throws the `ArgumentError` of `N_max`, not an `InexactError`: at a trial
  point it stopped the calibration of Variance Gamma to DAX with `CosMethod(1e-4)`.
- Heston in `Float32`: the bound of the range search is a `Float32`, to a tolerance of that type (#159). It was found in
  `Float64` to `1e-12`, with run-time dispatches in every `CosMethod(ε)` price. `LewisMethod(ε)` and
  `CarrMadanLewisMethod(ε)` are inferred for binaries too, in every float type.
- FinancialMonteCarlo 0.12.2 is required.

## 0.11.3 (2026-12-23)

- `CosMethod` under Enzyme over ForwardDiff on Julia 1.10: 0.11.2 threw an `IllegalTypeAnalysisException`, where 0.11.1 worked
  (Black-Scholes, as in the implicit derivatives of FinancialCalibrator). Prices do not change.

## 0.11.2 (2026-12-23)

- `CosMethod` smiles: every strike has its own truncation range, at the cost of a shared one (#155, D-023). A smile gives the
  prices of its options one by one and needs no more terms than the one at its largest strike: `CosMethod(1e-6)` takes 3-66% fewer
  terms on strikes from 70 to 130, most at short maturities, and most prices and gradients are faster at the same number of terms
  too. On the GPU, at the same number of terms, prices take 0.75-1.04 of the time and ForwardDiff gradients 0.81-1.07; Zygote
  gradients of a smile are slower, 0.99-1.19 (#160).
  At a given `N` the prices of a smile change (they are more accurate); single options change by rounding only.
- ForwardDiff: the delta of a `CosMethod` smile sums plain numbers, 1.6-2.5x faster at the same number of terms (#155).

## 0.11.1 (2026-12-22)

- Julia 1.10: every price and density is inferred, with PatternVectors 0.1.16 (#137): `LewisMethod` and
  `CarrMadanLewisMethod` 12-17x faster there on a Heston smile, `CosDensityMethod` works with Enzyme, and Enzyme's forward mode needs no
  runtime activity. Nothing changes from Julia 1.11 on.
- `CosMethod(ε)`: the range is sized for the price tolerance alone, tail probability `ε / (4P)`; the floor of `1e-14`, from
  when the range was a constant for the derivatives, is gone (#141, #148, D-022): 5-60% fewer terms at the same accuracy of
  the price and of its derivatives. Prices move within `ε`. `cos_fixed_method` always returns a `tail`.
- `CosMethod(ε; gradient_tolerance)`: the number of terms also covers the first derivatives, whose series converges more
  slowly: the error of `θ ∂V/∂θ` stays below the tolerance, where `CosMethod(ε)` leaves up to 55 ε (#148).
- `CosMethod(ε)` and `LewisMethod(ε)` choose their terms 5-12x faster: the characteristic function is evaluated at the
  frequencies around the cutoff, about 150 instead of 2048, for the same terms. A 13-strike `CosMethod(1e-6)` smile takes
  16 μs instead of 139 (Black Scholes), 40 instead of 276 (Kou), 94 instead of 494 (Heston).
- One complex step, `sqrt(eps(s))`, in the Chernoff search of every model (#149).

## 0.11.0 (2026-12-19)

- Breaking: the complex `fft` support is removed (#143). With FinancialFFT loaded, FFTW's `fft`/`fft!` were
  differentiable on DualNumbers, HyperDualNumbers, ForwardDiff and TaylorSeries numbers, and under ReverseDiff,
  Mooncake and Enzyme, for any caller; `plan_fft_mod!`, `fft_mod!` and `InPlaceFFTPlan` are gone too. No pricer or
  density has used them since the Carr-Madan methods moved to `brfft` (#43, 0.10.2). The `brfft_mod` rules stay.
- `CosMethod(ε)`: the tail of the truncation range is ε/(4P), from the periodic extension of the put, and the range is
  computed once (#138, #139): 1.5-1.8x faster.
- The value of a number without its derivatives (`v_value_mod`) is FinancialToolbox's `PrimalValues.innermost_value`
  (FinancialToolbox 0.8.9, now a direct dependency): every dual type and nesting, HyperDualNumbers over ForwardDiff
  included; the identity on IEEE floats (#145). The five extension methods are removed.
- Removed the dead `density_array(::CosDensity, y, ::SerialMode)`: `CosDensityMethod` prices through its own
  `density_integral_price` (#144).
- CI on Julia lts (1.10) and 1 (#142). On Julia 1.10, `CosDensityMethod` fails with Enzyme (the coefficients of the
  density are not inferred there, #137); it works from Julia 1.11.

## 0.10.10 (2026-12-18)

- ForwardDiff smiles (COS, Lewis): the Clenshaw sums of dual coefficients and dual points run at plain θ, the θ partials
  as one more coefficient partial (#128, D-021). Heston COS gradient in 3 parameters 1.5x faster on Julia 1.12, 2.4x on
  1.13, where dual recurrences of 3-4 partials compile badly (JuliaLang/julia#65855).
- HyperDualNumbers 4.1 required (was 2, 3, 4): its `real`, `imag`, `conj` and `sincos` of hyper-duals (JuliaDiff/HyperDualNumbers.jl#43)
  replace the overloads of the extension and the `real_mod`, `imag_mod` and `conj_mod` hooks, now removed.

## 0.10.9 (2026-12-17)

- Compat FinancialMonteCarlo 0.12 (its `get_parameters` returns a NamedTuple; not used here).

## 0.10.8 (2026-12-17)

- Fewer arrays per price (#111, D-018): the maturity inside the Lévy exponent broadcasts, one copy of the Lewis nodes,
  the quadrature weights in the Lewis coefficients, Heston's exponent as one fused broadcast (Zygote keeps the steps).
  Prices unchanged; Heston Lewis loss 23% faster, VG Lewis 6%; Heston gradients: Mooncake 16-35%, ForwardDiff and
  Enzyme forward 8-15% faster, Enzyme reverse 5-10% slower. Requires PatternVectors 0.1.14.
- `density_values` of a `CosDensity` on the CPU: the points eight at a time in the Clenshaw sums, the ones left over four at a time (#123, D-020), 2x faster
  at 101 points and 3x at 1001 (Heston density).

- The lane code of the Clenshaw sums is generic; the count stays 4, the fastest on Skylake, Granite Rapids and Neoverse
  N2 in Float64 and Float32 (#120, D-019). `benchmark/lanes.jl` and the `Lanes` workflow measure it on x64 and Arm.

### Performance

- CPU smiles (COS, Lewis): the Clenshaw sums run four strikes per loop over the coefficients (#118, D-017), the same
  prices in Float64 up to rounding (bit-identical on Julia 1.13). Loss of 9 maturities × 12 strikes: VG Lewis 25% faster, Heston Lewis 26%, VG Cos 9%, Heston
  Cos 6%; Mooncake gradients of the Lewis losses 8-16% faster.

## 0.10.7 (2026-12-14)

### Performance

- Mooncake (reverse mode, CPU): the Clenshaw sums of the COS and Lewis smiles and of `CosDensity` are primitives whose
  rules add into the tangents (#111), instead of Mooncake's derivative of the recurrence, which recorded every term of
  every strike. Gradient of a 101-strike smile: VG Lewis 11.0 → 3.0 ms, Heston `CosMethod(1024)` 5.1 → 2.6 ms, Heston
  `CosMethod(1e-6)` 1.31 → 1.00 ms; the same gradients.

## 0.10.6 (2026-12-13)

### Features

- `CosMethod(N; tail)`: the tail probability of each side of the truncation range (default `nothing`, the `1e-14` of
  before, so prices are unchanged). Since the range keeps its derivatives (#64), a looser tail gives the derivatives of
  the prices it computes: it narrows the range, so fewer terms reach the same accuracy of the series, the truncated
  mass bounding the error. Heston smile, 96 terms: largest error 2e-5 with the default tail, 1e-7 with `tail = 1e-8`.
  `FinancialFFT.cos_fixed_method(CosMethod(ε), model, und, zero_rate, payoff)` returns the `CosMethod(N; tail)` that
  prices as the tolerance does there, bit for bit (FinancialCalibrator.jl#55 sizes it once per maturity).

### Changes

- `CosMethod` (fixed and from a tolerance) differentiates its truncation range (#64, D-016): the optima of the Chernoff
  bound are constants and the ends of the range, the frequencies and the payoff coefficients follow the parameters, on
  every back-end. The derivatives are those of the price as computed, also where the series has not converged: on a
  Heston smile with `CosMethod(64)` the gradients of ForwardDiff, Zygote, ReverseDiff, Mooncake and Enzyme went from
  5e-5 to 1e-8 of central differences, and FinancialCalibrator's Heston calibration on DAX with `CosMethod(128)`
  converges (FinancialCalibrator.jl#66; it stopped after 113-123 loss calls). Prices are unchanged bit for bit;
  gradients cost more, since the frequencies and the payoff coefficients are no longer constants (best of
  four fresh processes: Heston smile of 101 strikes, `CosMethod(256)`, ForwardDiff +10%, Zygote +7%, Mooncake -4%, Enzyme
  +23% forward and +26% reverse, about +5% at 1024 terms; a Black-Scholes option, `CosMethod(256)`, ForwardDiff +19%,
  Zygote +69%, Enzyme reverse +62%). The squares of the complex argument of the Black-Scholes and Merton
  exponents are products (ReverseDiff could not take `Complex{TrackedReal}^2`), the same values. On the GPU (MX150,
  `CosMethod(1024)`, Heston smile of 101 strikes): the price +8%, one more kernel for the frequencies; ForwardDiff
  +2-7%, Zygote +25-31%, Mooncake -1-4% (D-016).

## 0.10.5 (2026-12-08) and before, since 0.10.4

### Features

- Mooncake on the GPU differentiates every method (#63, Mooncake 0.5.74, CUDA 6.5.1), the Carr-Madan methods and
  `FFTDensityInverter` included: the `fft`/`brfft_mod` rules of the Mooncake extension accept `CuArray`s, the Lagrange
  and density stencils are zero-derivative primitives, and `FFTDensityInverter` evaluates the vectorised exponent and
  gathers a smile through a vector. Gradients within 1e-11 of ForwardDiff; the 24 `Broken` entries of the GPU suite are
  tolerances.

### Fixes

- Mooncake gradients of `CosDensityMethod` were 1e-8 off (#106): the range went through `v_value_mod`, the identity
  for Mooncake on floats, and on the GPU Mooncake differentiated `ignore_derivatives_mod` of an array as the identity.
  The range goes through `ignore_derivatives_mod`, now a zero-derivative primitive on arrays too: 1e-15.
- Mooncake gradients of `CosMethod` were up to 2e-8 off (#108, `CosMethod(ε)`; 3e-11 on a smile with fixed `N`): the
  range came through `v_value_mod` too. Now 1e-12.

### Performance

- #106: `CosDensityMethod` prices with the Simpson sums of the density times the payoff in closed form (geometric
  series on the uniform grid of each strike, constants for differentiation), the same quadrature regrouped, prices
  within 1e-13. GPU (MX150), Heston smile of 101 strikes, Float32: price 4.7 → 0.8 ms, gradient ForwardDiff
  52 → 1.3 ms, Zygote 40 → 6.8 ms, Mooncake 5.3 s → 6.2 ms, device memory per gradient 438 → 1 MB (Float64: price
  18 → 1.6 ms, ForwardDiff 648 → 2.1 ms). CPU, Heston: smile price 30 → 8.8 ms, single option 333 → 116 μs, every
  back-end 3 to 2000 times faster (ForwardDiff smile 135 → 9.2 ms, Enzyme reverse 102 → 14 ms, ReverseDiff 55 s → 28 ms).

- #107: a ChainRules `rrule` for `phased_cos_sum`, the smile series of Lewis and COS outside `SerialMode`, used by
  Zygote and by Mooncake (`@from_rrule`). GPU, Float32, Heston smile of 101 strikes, gradient in 7 inputs: Lewis
  Mooncake 5.7 → 4.8 ms, Zygote 6.1 → 5.9 ms, COS Mooncake 5.5 → 5.2 ms; prices, ForwardDiff and the COS tasks
  unchanged within noise.

- #42 step 1: the binary Lewis integrand in complex form on the CPU: a binary price 1.8 times faster (Black–Scholes,
  `LewisMethod(600, 20000)`, 371 → 209 μs), every back-end as fast or faster (ForwardDiff 754 → 556 μs, Enzyme forward
  969 → 490 μs, reverse 1226 → 839 μs, Mooncake 2856 → 2382 μs); the GPU keeps the split form, faster there for Zygote
  and Mooncake.

- Zygote (#98): the constants of the Lewis, COS and CosDensity paths (grids, ranges, nodes, the Clenshaw trim, the
  Lagrange stencils, `float_type`) are named functions marked `@non_differentiable` instead of `@ignore_derivatives`
  blocks, whose closures Zygote traces at ~2.4 μs each: Zygote gradients 2-5% faster, 17% on a Black–Scholes COS price;
  nothing changes for the other back-ends (D-013).
- Enzyme (D-014): the constant setup of the COS pricer is inactive; `exp_mod` has forward and reverse rules (one `exp`
  and one `sincos` per node); the Clenshaw loops are `@inbounds`. Gradients as multiples of the price (smiles of 41
  strikes): Enzyme forward 1.68-3.04 against ForwardDiff 2.17-3.26 on Heston and Variance Gamma by Lewis and COS
  (before: 1.99-3.60); Enzyme reverse on a Black–Scholes COS price 3.51 → 2.00, on a Lewis price 3.97 → 2.21, on a
  Variance Gamma COS smile 3.49 → 2.86. Prices 4-7% faster (`@inbounds`).

### Documentation

- AD on the GPU (`docs/src/ad.md`, `benchmark/ad_gpu.jl`): every method and back-end in Float32, the precision to use on
  consumer GPUs; ForwardDiff is the fastest on every method but `CosDensityMethod` (Zygote), Enzyme fails on every
  method (EnzymeAD/Enzyme.jl#4094). The benchmark runs each row in a process of its own (#106).

- A Theory page, "The Dual Spectral Theorem" (#49): `LewisMethod` with a `TaylorSeries.Taylor1` parameter gives every
  derivative of a price up to order `n`, for any model and parameter (Faà di Bruno on `exp` of the characteristic
  exponent), the frequency space form of the Spectral Theorem of VibratoMonteCarlo.jl, linked both ways. The identities
  of the polynomial multipliers (`d`, `r`, `S0`: the Greeks of a call from the prices of a call, a digital and an
  asset-or-nothing option, in every Lévy model) are computed at build time, and the integrability limit of Variance
  Gamma is shown on a gamma that does not converge.

### Tests

- Suite `spectral`: `Taylor1` against nested ForwardDiff, and the identities of `d`, `r`, `S0` on Black-Scholes,
  Merton and Variance Gamma (`rtol = 1e-12`).

## 0.10.4 (2026-12-01)

### Fixes

- Float32 on the CPU (#96): the decaying exponentials of the characteristic functions (`exp(ψ)` at large frequencies,
  `exp(-γT)` in Heston, the Merton jump term) fell into the subnormal range, where each operation costs tens of normal
  ones. They go through the new `exp_or_zero` hook, exactly zero below `sqrt(floatmin)`, and the Clenshaw sums skip the
  zero tail. Heston smile of 500 strikes in Float32: `CosMethod(1024)` 4.35 → 0.39 ms, `LewisMethod(400, 4096)` 42.7 →
  2.79 ms (Float64: 1.07 and 4.59 ms). The grid search of `CarrMadanMethod(ε)` and
  `CarrMadanLewisMethod(ε)` skips its negligible terms (20-25% faster in Float32). Prices are bitwise unchanged on
  every method, six models, two maturities, calls and binaries, in Float32 and Float64. Measured against 0.10.3 on
  smiles of 500 strikes (Heston, BS, VG; COS, Lewis, Carr-Madan, Carr-Madan-Lewis): Float32 up to 21 times faster
  (Heston Lewis), Float64 4.5-5 times on Black-Scholes COS and Lewis, no case slower beyond noise (5%). On CUDA (MX150)
  the device has no subnormal penalty: no case slower (Carr-Madan within 2% over five rounds), Black-Scholes COS and
  Lewis in Float32 1.65-2.2 times faster.

## 0.10.3 (2026-11-30)

### Changes

- `LewisMethod` on a single option reduces the integrand with `dot(weights, integrand)` (PatternVectors' lazy `dot`):
  2-10% faster on the price and most AD back-ends, none slower. `LinearAlgebra` (stdlib) becomes a dependency.

## 0.10.2 (2026-11-30)

### Changes

- `CarrMadanMethod` and `CarrMadanLewisMethod` (#43, #88): the trapezoidal sum on the whole line is real, so it is
  transformed by a complex-to-real FFT of length `2^(Npow + 1)` on the same `2^Npow + 1` nodes. The log-strike step
  halves to `π / A`, and the six-point interpolation in the strike, which limits the prices at a fixed `A`, errs 40-60
  times less. Prices at a given `(A, Npow)` change (more accurate) and take 10-55% longer; `(A / 2, Npow - 1)` gives the
  prices of `(A, Npow)` in 0.10.1, faster. With a tolerance, `CarrMadanMethod(ε)` and `CarrMadanLewisMethod(ε)` pick half
  the `A` and one power of two less: pricing 1.0-2.5 times faster at the same accuracy.
- `conj_mod` hook (HyperDualNumbers has no `conj` for complex hyper-duals; JuliaDiff/HyperDualNumbers.jl#43).

### Fixes

- GPU suite: the Black-Scholes pricer of the tests used an undefined `und` since 0.8.0.


## 0.10.1 (2026-11-27)

### Fixes

- `CosMethod(ε)` under ForwardDiff: when the tail probability of the range falls below its 1e-14 floor (large strikes,
  DAX at ε = 1e-10, FinancialCalibrator#10), the tail was a dual number and reached the bracketing of the Chernoff
  optimum (`MethodError: no method matching Float64(::Dual)` in `copysign`). The tail is a constant, as the floor.

## 0.10.0 (2026-11-26)

### Breaking

- `CosMethod` holds `N` in a `grid` field (see below); prices of `CarrMadanMethod` and `CarrMadanLewisMethod` with
  given parameters change (trapezoidal weights, #104).

### Changes

- `CosMethod(ε; N_max = 2^20)` (#48, #101): the number of terms chosen at pricing time from a price tolerance, from the
  decay of the characteristic function and the width of the truncation range. Breaking: `CosMethod` holds `N` in a
  `grid` field (`method.grid.N`); `CosMethod(N; mode)` is unchanged. At the Kou optimum of #101 it takes 1456 terms at
  T = 1/6, where `CosMethod(512)` errs by 1e-2.
- `CarrMadanMethod` and `CarrMadanLewisMethod` integrate with the trapezoidal rule (half weight at `v = 0`) instead of
  Simpson's (#104): the integrand is even and has decayed at `A`, so the rule errs only by aliasing at the period `2b`,
  while Simpson's added copies at half the period. Same accuracy with half the nodes; with a tolerance, `Npow` is one
  smaller in most cases (errors 0.13-0.31 ε measured). Prices with given `(A, Npow)` change, towards the exact ones.

## 0.9.0 (2026-11-26)

### Breaking

- `LewisMethod` holds its parameters in a `grid` field (`QuadratureGrid(A, N)` or `QuadratureTolerance(ε, N_max)`), as
  the Carr-Madan methods: `method.A` and `method.N` are now `method.grid.A` and `method.grid.N`. The constructors
  `LewisMethod(A, N; mode)` are unchanged.

### New

- `LewisMethod(ε; N_max = 2^20 + 1)` (#48): `A` and `N` chosen at pricing time from a price tolerance, for the model,
  the maturity and the strikes. `A` from the tail of the modulus of the characteristic function on the line
  `Im(u) = 1/2`, the step from the aliasing copies (closed form for vanilla options, a Chernoff bound for binaries).
  Errors 0.23-0.6 ε measured; a Black–Scholes smile at ε = 1e-9 takes 547 nodes instead of the 20000 of
  `LewisMethod(600, 20000)`. `FinancialFFT.quadrature_grid` returns the chosen `(A, N)` for repeated pricing.

### Other

- Docs, calibration page (#102): the Levenberg–Marquardt loop stops on the gradient (`norm(Jᵀe) < 1e-12`) instead of
  a damped step, and accepts a step that leaves the loss within its rounding if it halves the gradient; it reaches the
  stationary point in 6 steps instead of stopping 2e-8 from it after 18 rejected steps.
- `test/Project.toml`: compat entry for FinancialFFT itself.

## 0.8.1 (2026-11-25)

- 0.8.0 committed a `[sources]` path to a local FinancialMonteCarlo in `Project.toml`, which broke CI (installs from a
  registry were not affected); removed. The README, the docs figures and the docs text still built the models with an
  underlying; converted to FinancialMonteCarlo 0.10.

## 0.8.0 (2026-11-25)

### Breaking

- FinancialMonteCarlo 0.10 (FinancialMonteCarlo#72): the models hold only their parameters, and the underlying is an
  argument: `pricer(model, underlying, zero_rate, method, payoff)` and `density(model, underlying, zero_rate, method, T)`,
  with `underlying = Underlying(S0, d)`. `ZeroRate` takes a number or a curve (`ZeroRate(FinancialMonteCarlo.Curve(r, T))`,
  `ZeroRate(FinancialMonteCarlo.ImpliedCurve(r, T))`); `ZeroRateCurve` and `ImpliedZeroRate` are gone. The
  characteristic exponents and the truncation range take the model alone.

### Other

- Real-series pullback of `clenshaw_cos_sum` (CosDensity under Zygote), 4-14% faster (#74).
- `density_array` is required of a density type, no default (#78).
- `@muladd` in the remaining real multiply-adds where not slower (#100).
- Mooncake differentiates Lewis, COS and `CosDensityMethod` on the GPU with Mooncake 0.5.72 (#63).

## 0.7.0 (2026-11-22)

### Breaking

- Invalid arguments of the method constructors (`A`, `Npow`, `α`, `ε`, `Npow_max`, `N`, `M`) throw a `DomainError` with
  the offending value instead of an `AssertionError` (#89, as FinancialMonteCarlo#71): code that catches
  `AssertionError` must catch `DomainError`. The checks can no longer be disabled.
- The five-argument `pricer(model, zero_rate, method, payoff, mode)` and `density(model, zero_rate, method, T, mode)`,
  deprecated since 0.4, are removed (#93): the mode is part of the method, use
  `pricer(model, zero_rate, FinancialMonteCarlo.with_mode(method, mode), payoff)` (or the `mode` keyword of the
  constructor).
