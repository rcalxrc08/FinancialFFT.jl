# Decisions

_Architecture decisions, oldest first. Append; a reversed decision gets a new entry that says "supersedes D-NNN"._
(Layer 3 reference.) Read before a refactor: a structure that looks accidental may be an entry here.

## D-001 An extension of FinancialMonteCarlo

- **Decision:** reuse FinancialMonteCarlo's processes, options, rates and `pricer`; add only methods.
- **Why:** one call for Monte Carlo and Fourier prices; no duplicated model types.
- **Consequences:** `mission.md`; compat on FinancialMonteCarlo follows its releases.
- **Status:** active

## D-002 (#55) The execution mode is a field of the method

- **Decision:** `pricer` always takes five arguments (four before 0.8: the underlying was a field of the model, FinancialMonteCarlo#72); `mode` is a keyword of every constructor; `with_mode` rebuilds.
- **Why:** FinancialMonteCarlo 0.6 moved modes into methods; one dispatch path for CPU and GPU.
- **Consequences:** the five-argument forms, deprecated in 0.4, were removed in 0.7 (#93).
- **Status:** active

## D-003 (#38) Chernoff truncation range with Brent's method

- **Decision:** the COS and density range from a Chernoff bound, solved by `brent_root` in transformed coordinates.
- **Why:** 4-26 exponent evaluations against 102-115 for bisection; range 3-18 times faster, accurate to 1e-13.
- **Consequences:** `range.md`; a new process with semi-heavy tails needs `exponential_moment_bound`.
- **Status:** active

## D-004 (#39) Quintic Lagrange interpolation at the strikes

- **Decision:** `grid_interpolate` with 6-point Lagrange and gathers.
- **Why:** 65 times more accurate than the cubic spline; differentiable by every back-end, on the device.
- **Consequences:** strike derivatives jump by ~1e-8 at the nodes (C⁰).
- **Status:** superseded by D-036

## D-005 (#44) Hermitian FFT density through `brfft_mod`

- **Decision:** the FFT density evaluates half the spectrum and transforms with `brfft`.
- **Why:** 40-47% faster, 43% less memory; a half-length complex FFT was twice as slow.
- **Consequences:** `brfft_mod` methods in every AD extension; `densities.md`, `fft_utils.md`.
- **Status:** active

## D-006 (#50) FFTA for non-IEEE floats

- **Decision:** FFTA (not GenericFFT.jl, not the own radix-2) for BigFloat, Float16, DoubleFloats.
- **Why:** faster `brfft`, errors of 1-3 eps against 3-27; 1.3-3.6 times faster than the radix-2 it replaced.
- **Consequences:** `InPlaceFFTPlan` (removed 2026-12-18 with the dead complex `fft` support); `fft_utils.md`.
- **Status:** active

## D-007 (#62) Enzyme through EnzymeCore only

- **Decision:** Enzyme support lives in an EnzymeCore extension (inactive marks, FFT rules); no Enzyme code in the core;
  no float ranges anywhere.
- **Why:** EnzymeCore is light; float ranges fail (EnzymeAD/Enzyme.jl#4016, FinancialCalibrator.jl#41).
- **Consequences:** constant setup in named functions; comprehension grids.
- **Status:** active

## D-008 (#47, #77) Zygote rules for Clenshaw and the vectorised exponent

- **Decision:** ChainRules rules for the Clenshaw sums and `characteristic_exponent_vi` (value and pullback in one
  `rrule_via_ad`).
- **Why:** Zygote was O(N²) on the loops (26 s, 26 GiB on a COS smile); recomputing the exponent cost 5-25%.
- **Consequences:** `fft_utils.md`, `charexp.md`.
- **Status:** active

## D-009 (2026-11-22) Layered context (ICM)

- **Decision:** the repository context follows the Interpretable Context Methodology: `CLAUDE.md` (L0), `CONTEXT.md`
  routing (L1), stage contracts (L2), `references/` (L3), `state/` (L4); `test/context.jl` keeps it in sync (#97).
- **Why:** the 5306-word `CLAUDE.md` loaded everything for every task; the layout worked in FinancialCalibrator and
  VibratoMonteCarlo.
- **Consequences:** `src/methods/` split into stage folders; every source file belongs to a contract.
- **Status:** active

## D-010 (#89) Explicit exceptions for invalid arguments

- **Decision:** constructors throw `DomainError(value, msg)` for a number out of its domain (`ArgumentError` for an
  invalid combination, as `fft_parameters.jl` already did), through one validation function per constructor in
  `src/01_hooks/checks.jl`, marked `@non_differentiable` and called without `@ignore_derivatives`; `@assert` stays for
  internal invariants (the NaN check of `fft_density_values`).
- **Why:** an `AssertionError` cannot be told apart from a bug and may be disabled, so FinancialCalibrator could not catch
  invalid parameters (same change as FinancialMonteCarlo#71); an `@ignore_derivatives` block is a closure whose captures
  Zygote traces, ~11 μs each (FinancialMonteCarlo#80).
- **Consequences:** breaking for callers catching `AssertionError` (0.7, `NEWS.md`).
- **Status:** active

## D-011 (2026-11-30, #43) Carr-Madan on the whole-line trapezoidal sum, a complex-to-real FFT of length 2N

- **Decision:** both Carr-Madan methods evaluate the integrand on the N + 1 nodes `0, dx, …, A` (weight 0 at `A`) and
  transform the Hermitian vector with `brfft_mod(conj(c), 2N)`; the log-strike grid has step `π / A` on `[-b, b)`, and
  the interpolation bound of `fft_parameters.jl` uses `θ = π v / A`.
- **Why:** the half-line trapezoidal sum is real on the whole line, so the complex FFT of length N computed an imaginary
  part to drop; the complex-to-real transform of length 2N returns the same prices on every other strike plus the
  strikes in between, which halves the step of the 6-point interpolation that limits the prices at a fixed `A` (#88):
  errors 40-60 times lower. `brfft` is 1.1-1.5 times slower than `fft` of length N, so at equal accuracy
  (`(A/2, Npow - 1)`) pricing is 1.0-2.5 times faster, at a fixed `(A, Npow)` 10-55% slower. Packing the even and odd
  outputs in one complex FFT of length N measured slower than `brfft`; the transform of the old method's input
  (not Hermitian) needed its Hermitian part first and gained nothing (#43).
- **Consequences:** prices at a given `(A, Npow)` change (more accurate); `CarrMadanMethod(ε)` picks half the `A` and one
  power of two less. Caching the `brfft` plan across calls (FinancialCalibrator's loss) is left to the caller.
- **Status:** active

## D-012 (2026-11-30, #96) No subnormals: decaying exponentials through `exp_or_zero`

- **Decision:** every exponential that decays with the frequency (`exp(ψ)` of a characteristic function, `exp(-γT)` in
  Heston, the Merton jump term) goes through `exp_or_zero`, exactly zero where `Re x < log(floatmin) / 2` of the
  value type (the test on `v_value_mod`, the argument replaced so no subnormal exponential is computed), in every mode;
  the CPU Clenshaw sums start at the last coefficient above `floatmin / eps` (`clenshaw_trim`, once per series).
- **Why:** in Float32 these values reach the subnormal range (below 1.2e-38), and each CPU operation on a subnormal costs
  tens of normal ones, in every kernel that reads them: Float32 was 2-10 times slower than Float64 on Heston (COS,
  Lewis smiles, CosDensity, Carr-Madan). The dropped values are below `sqrt(floatmin)`, about 1e-19 (Float32) and
  1e-154 (Float64), far below the rounding of a price; prices were bitwise unchanged on every method, six models, two
  maturities, calls and binaries, in both precisions. `floatmin / eps` (a first version) left no margin for the
  products with the quadrature weights (about eps at the end of a Carr-Madan grid), which were still subnormal. Flushing subnormals with
  `set_zero_subnormals` instead would change the state of the caller's thread and miss FFTW's threads.
- **Consequences:** a new rule in `conventions.md` and `CLAUDE.md`. The thresholds use `floatmin` and `eps` of the type:
  `eps(v)` of a small value is itself subnormal (a first version did this). The error bounds of the tolerance forms
  use `exp_or_zero` too, and `interpolation_frequency_bound` skips the terms whose sum is below `ε eps`. The CUDA path gains the same test, where
  subnormals cost nothing; the GPU suite has to confirm it.
- **Status:** active

## Search visibility (2026-12-02)

The docs set `canonical` to https://rcalxrc08.github.io/FinancialFFT.jl/, so the versioned and unversioned copies of a page count as one for search
engines, and `CITATION.cff` gives GitHub and Zenodo the citation metadata; the GitHub description, homepage and topics
were set at the same time.

## D-013 (2026-12-03, #98) Constants for differentiation in named `@non_differentiable` functions

- **Decision:** the setup of a pricing path that is a constant for differentiation (grids, truncation ranges, nodes and
  weights, the Clenshaw trim index, the Lagrange stencils, `float_type`, `to_float_type`) is a named function marked
  `ChainRulesCore.@non_differentiable` and called directly, not a `ChainRulesCore.@ignore_derivatives` block. Its values
  still come through `v_value_mod`/`ignore_derivatives_mod`, which ForwardDiff, ReverseDiff, Mooncake and Enzyme need
  (none of them reads the mark, as none read the macro).
- **Why:** a block builds a closure whose captures Zygote traces, ~2.4 μs each with Zygote 0.7.20 against nothing for a
  marked function (FinancialMonteCarlo#80, FluxML/Zygote.jl#1753). Zygote gradients of Heston, best of four rounds in
  fresh processes alternating old and new: Black–Scholes COS option 323 → 267 μs (−17%), COS smile and option, Lewis
  smile, CosDensity and FFTDensityInverter 2-5% faster, Lewis option −2%, none slower (control: an unchanged
  Carr-Madan-Lewis smile −2%, the noise).
- **Consequences:** the rule in `CLAUDE.md` and `autodiff.md`. Carr-Madan and the FFT density keep their blocks (under 0.1%
  and 0.4% of their gradients; replaced since, D-034). A variable assigned in a block no longer risks a `Core.Box`.
- **Status:** active

## D-014 (2026-12-03) Enzyme: inactive setup where nothing is stored, a rule for `exp_mod`, `@inbounds` Clenshaw loops

- **Decision:** the Enzyme extension marks inactive the setup functions whose results are not stored next to active data
  (`cos_strike_range`, `cos_frequencies`, `cos_payoff_coefficients`, `cos_density_range`, `cos_series_weights`,
  `constant_integration_grid`, `clenshaw_last_index`, the Lagrange stencils, `float_type`, `to_float_type`), not
  `lewis_nodes` nor `cos_density_frequencies`, whose arrays live in structs with active fields (an
  `EnzymeRuntimeActivityError` otherwise); it gives `exp_mod` forward and reverse rules with one `exp` and one `sincos`;
  the Clenshaw loops are `@inbounds`.
- **Why:** the user's target, Enzyme faster than ForwardDiff in both modes. Measured (gradient time as a multiple of the
  price, fresh processes, 41-strike smiles, `test` environment): Enzyme forward Heston COS 3.12 → 3.04 (ForwardDiff 3.26),
  Heston Lewis 3.21 → 2.30 (2.53), VG Lewis 1.99 → 1.68 (2.17), VG COS 2.47 → 2.40 (2.77); reverse BS COS price 3.51 →
  2.00, BS Lewis price 3.97 → 2.21, VG COS 3.49 → 2.86, Heston COS 3.69 → 3.39. A reverse rule for `clenshaw_exp_sum`
  built on its ChainRules pullback was slower (Heston COS reverse 3.28 → 3.81) and was dropped.
- **Consequences:** Enzyme forward beats ForwardDiff on every smile (in FinancialCalibrator it already did: Heston loss
  gradient 6.8 against 9.1 ms). Reverse mode stays slower than ForwardDiff below about 5 parameters, as a reverse pass
  costs 2-3 prices against half a price per parameter in forward mode; single options of one parameter stay faster with
  ForwardDiff (BS COS 1.25 against Enzyme forward 1.34). Next for reverse: the Heston characteristic exponent broadcast
  (half of its reverse time) and the Clenshaw tape of the smiles.
- **Status:** active

## D-015 (2026-12-05, #106, #108) Ranges and grids through `ignore_derivatives_mod`; closed-form CosDensity sums

- **Decision:** a range or grid that must stay constant for every back-end goes through `ignore_derivatives_mod`
  (Mooncake: a zero-derivative primitive on IEEE floats and on arrays of them), not through `v_value_mod` alone, and is
  computed in a function marked `@non_differentiable` (Zygote: the hook on a scalar outside such a function is the
  identity). `v_value_mod` stays where only the value is read (a test, an integer conversion). `CosDensityMethod` prices
  with the Simpson sums of the density times the payoff in closed form (geometric series on the uniform grid of each
  strike, `cos_density_strike_sums`), in every mode.
- **Why:** `v_value_mod` is the identity on floats and Mooncake reads no ChainRules mark: the ranges of `CosDensity`
  and `CosMethod` moved with the parameters, Mooncake gradients 1e-8 and 2e-8 off (now 1e-15 and 1e-12); on the GPU
  Mooncake differentiated the broadcast of the hook over an array as the identity. The closed form removes the
  (M + 1) × K × (N + 1) broadcast: GPU Float32 smile gradient ForwardDiff 52 → 1.3 ms, Mooncake 5.3 s → 6.2 ms, memory
  438 → 1 MB; CPU every back-end 3-2000x faster; prices within 1e-13 of the node-by-node sum.
- **Consequences:** the rule in `CLAUDE.md` and `autodiff.md`. Float32 prices of `CosDensityMethod` lose a little
  (vanilla smile 6e-5 against 4e-5 relative to Float64). `density_integral_price` with explicit nodes stays for
  `FFTDensity`.
- **Status:** active

## D-016 (2026-12-13, #64) The truncation range of `CosMethod` keeps its derivatives

- **Decision:** `CosMethod`, fixed and from a tolerance, differentiates its truncation range. `N`, the tail probability
  and the optima `s*` of the Chernoff bound of each tail are constants (`cos_bound_and_terms`,
  `chernoff_optimum_constant`, through `ignore_derivatives_mod`: `@non_differentiable` for Zygote, inactive for Enzyme,
  zero-derivative primitives for Mooncake). The ends `driftT ± t(s*; θ)` (`chernoff_range`), the frequencies
  (`cos_term_indices(N, mode) .* du`) and the payoff coefficients follow the parameters on every back-end; the extreme
  strikes of a smile stay constants. The densities keep a constant range (D-015).
- **Why:** with a constant range the derivatives are those of a series whose range does not follow the parameters: once
  the series has not converged they are not the derivatives of the price. FinancialCalibrator.jl#66: Heston calibrated
  to DAX (5 July 2002, 104 quotes) with `CosMethod(128)` stopped unconverged after 113-123 loss calls, its ForwardDiff
  gradient 9% off central differences near the optimum; with the range differentiated it matched them to 7e-7 and the
  calibration converged in 41 loss calls. On a Heston smile with `CosMethod(64)` the gradients of ForwardDiff, Zygote,
  ReverseDiff, Mooncake and Enzyme (both modes) went from 5e-5 to 1e-8 of central differences (their floor). The
  derivative at a constant `s*` is exact: `t'(s*) = 0` (envelope theorem), so nothing is differentiated through the
  search. #64 measured Greeks of order 2-4 up to 1000 times more accurate.
- **Consequences:** prices unchanged bit for bit. Gradients cost more: the frequencies and the payoff coefficients are
  no longer constants (2026-12-13, best of four fresh processes: Heston smile of 101 strikes, `CosMethod(256)`,
  ForwardDiff +10%, Zygote +7%, Mooncake -4%, Enzyme +23% forward and +26% reverse; a Black-Scholes option, ForwardDiff
  +19%, Zygote +69%, Enzyme reverse +62%). On the GPU (2026-12-13, MX150, CUDA.jl 6.6.0, Heston smile of 101 strikes,
  `CosMethod(1024)` in `CudaMode`, best of two fresh processes, Float64 / Float32): the price +8% / +9%, ForwardDiff
  +7% / +2%, Zygote +31% / +25%, Mooncake -4% / -1%; the price pays one more kernel for the frequencies
  (`cos_term_indices(N, mode) .* du`, 52 μs against 31 μs for the uploaded host comprehension). A compiled
  ReverseDiff tape freezes the optima of the range, not the range. The exception is in `CLAUDE.md` and `autodiff.md`.
  The `1e-14` floor of the tail, chosen for the derivatives of a constant range, is relaxed in D-022.
- **Status:** active; supersedes D-015 for the range of `CosMethod`.

## D-017 (2026-12-16, #118) The Clenshaw sums of a smile, four strikes per loop

- **Decision:** CPU smiles (COS, Lewis) sum their strikes through `clenshaw_exp_sums`, which on vectors of IEEE floats
  runs four strikes in one loop over the coefficients when they share the form of the recurrence; reverse rules
  (ChainRules, Mooncake) at the level of the whole smile, from the per-strike pullback kernel.
- **Why:** the recurrence of one strike is a chain of dependent FMAs, bound by latency: four lanes cost about one.
  9-maturity × 12-strike loss, minima of two fresh processes each against 0.10.7: prices VG Lewis 2.59 → 1.95 ms,
  VG Cos 1.51 → 1.38, Heston Lewis 4.85 → 3.58, Heston Cos 2.43 → 2.29; Mooncake gradients VG Lewis 10.3 → 9.4 ms,
  Heston Lewis 32.5 → 27.2 ms, Cos unchanged. Float64 sums bit-identical on Julia
  1.13 (local), within rounding on the 1.11 CI (the muladds of the lanes are fused differently).
- **Consequences:** `fft_utils.md`; other number types (dual numbers, Taylor series, ReverseDiff) keep one strike at a
  time; `CosDensity` (real coefficients, `clenshaw_cos_sum`) is not batched yet.
- **Status:** active

## D-018 (2026-12-16, #111) Fewer arrays per price: T in the Lévy broadcasts, one node copy, weights in the Lewis coefficients, a fused Heston exponent

- **Decision:** the Lévy `characteristic_exponent_vi` multiply by `T` inside their broadcast; `lewis_nodes` is a
  comprehension (one array); `lewis_coefficients` takes the quadrature weights (1 or 2: exact); Heston's vectorised
  exponent is one broadcast of the `@inline` kernel `heston_exponent`, except under Zygote (ChainRules rule to
  `characteristic_exponent_vi_steps`). PatternVectors 0.1.14 (a Rational in a mixed broadcast built once,
  PatternVectors.jl#31) is required.
- **Why:** GC was 6-10% of a loss. 9-maturity × 12-strike losses, minima of two fresh processes each against the merge
  of #119: prices Heston Lewis 4.34 → 3.36 ms, VG Lewis 1.93 → 1.81, Heston Cos 2.30 → 2.19, VG Cos 1.40 → 1.37;
  Heston gradients (Lewis / Cos) ForwardDiff 0.91 / 0.92, Mooncake 0.65 / 0.84, Enzyme forward 0.85 / 0.90, Zygote
  0.84 / 1.01, Enzyme reverse 1.05 / 1.10. Prices bit-identical (126 cases).
- **Consequences:** `charexp.md`; a fused kernel under Zygote is 10-13 times slower (generic broadcast of complex
  numbers): keep the steps for it.
- **Status:** active, except the steps for Zygote, replaced by a rule with closed-form partials (D-031).

## D-019 (2026-12-16, #120) Four Clenshaw lanes on every CPU, not configurable

- **Decision:** the lane code is generic (`Val(L)`), the count a constant: `clenshaw_lanes(::Type) = 4`. No CPU
  detection, no preference.
- **Why:** measured at 1, 2, 4, 8 and 16 lanes (`benchmark/lanes.jl`, the Lanes workflow), losses of 9 maturities ×
  12 strikes, Float64 and Float32, on Skylake (AVX2, the laptop), Granite Rapids (AVX-512, `ubuntu-latest`) and
  Neoverse N2 (Arm, `ubuntu-24.04-arm`): 4 lanes fastest on every price case but one (Heston Cos Float32 on Granite
  Rapids, flat within 1%). The limit is the FMA latency times the FMAs in flight, not the SIMD width: the register width
  rule (bytes ÷ sizeof(T), HostCPUFeatures) chose 8 lanes on AVX-512 (Heston Lewis 1.87 against 1.53 ms) and 2 on Arm
  (6% slower). Rejected with it: a Preferences.jl setting (user's choice: nothing to configure).
- **Why 4:** each step of a strike's recurrence waits for the FMA of the previous one (latency about 4 cycles), while
  the CPU starts 2 FMAs per cycle: 4 × 2 = 8 independent chains keep it busy. A complex series has 2 chains per strike
  (real and imaginary parts), so 8 / 2 = 4 strikes. The three CPUs share that latency and port count, whatever their
  SIMD width or the element type; more lanes run out of registers and push more strikes into the remainder. The
  general rule (L ≈ 8 / chains per input) and the recipe to apply it elsewhere are in
  `~/.julia/dev/kaimon-workflow/PERFORMANCE_APPROACHES.md` (outside the repository); a real series has one chain per
  input, so `CosDensity` (#123) should want about 8.
- **Consequences:** re-measure with the Lanes workflow on a new CPU family before changing the constant.
- **Status:** active

## D-020 (2026-12-16, #123) CosDensity at many points: eight points per loop

- **Decision:** `density_array` of a `CosDensity` at an `Array` (CPU) runs `clenshaw_cos_sums`, the real series at
  every point, `clenshaw_cos_lanes` = 8 points per loop over the coefficients when they share the form; ChainRules and
  Mooncake rules on the batch from the per-point kernel `clenshaw_cos_sum_pullback!`.
- **Why:** a real series has one chain of FMAs per point, so the rule of D-019 (FMA latency × FMAs per cycle ≈ 8
  chains) gives 8 lanes, not 4. Heston density (129 terms after trimming), `density_values`, fresh processes against
  #122: 101 points 32.1 → 16.3 μs (Float64), 37.4 → 16.9 μs (Float32); 1001 points 303 → 108 μs, 355 → 110 μs. Lane
  counts in a prototype: 101 points 4 lanes 18.0, 8 lanes 19.9, 16 lanes 26.0 μs; 1001 points 143, 108, 108 μs: 8 is
  within 10% of the best at 101 points and the best at 1001 (user's choice: one constant). Values within rounding of
  the per-point recurrence (rtol 1e-13). Lanes workflow on PR #124 (one run per count, μs, Float64/Float32), Zen 5
  (`ubuntu-latest`): 101 points 1 lane 15.1/18.0, 4 lanes 6.3/7.6, 8 lanes 7.5/8.0, 16 lanes 7.8/8.0; 1001 points
  146/177, 58.5/66.4, 44.3/44.7, 41.3/38.7. Neoverse N2 (`ubuntu-24.04-arm`): 101 points 19.0/21.5, 11.2/11.4,
  11.6/11.4, 12.2/11.3; 1001 points 187/211, 109/104, 89.7/85.6, 91.8/73.0. 8 lanes: 1.3-1.5x over 4 at 1001 points,
  within 0-19% of 4 at 101 points (101 = 12 × 8 + 5 left one at a time). So the points left over go four at a time
  before one at a time (user's choice, 8 → 4 → 1): laptop, fresh processes alternated, 101 points 14.5 → 12.9 μs
  (Float64), 15.1 → 13.5 μs (Float32); 1001 points unchanged (92 μs, 98 μs).
  Lanes workflow after the change, 101 points, 8 against 4 lanes (μs, Float64/Float32): Zen 4 8.1/8.6 against 7.7/9.4,
  Neoverse N2 10.8/10.9 against 11.3/11.4.
- **Consequences:** `densities.md`; the Lanes workflow measures the density cases too (`benchmark/lanes.jl`).
- **Status:** active

## D-021 (2026-12-18, #128) Dual smiles: the θ partials as one more coefficient partial, the sum at plain θ

- **Decision:** `clenshaw_exp_sums_parts` with dual coefficients and dual points (ForwardDiff extension) sums at the
  plain values of θ, with coefficients of N + 1 partials: the last one i k c, since ∂S/∂θ = S(i k c, θ); then
  ∂_j S = (∂_j S)|θ fixed + ∂_j θ ∂S/∂θ.
- **Why:** a recurrence with a dual t = 2 cos θ costs about twice one with a plain t, and Julia 1.13 (LLVM 20) compiles it
  badly at 3 and 4 partials (1.9-3.9x slower than 1.12, JuliaLang/julia#65855). The sums of 130 strikes × 300 terms:
  1.2-2.6x faster on 1.12, 1.3-4.0x on 1.13, for 1-5 partials; the gradient of a Heston COS smile in 3 parameters
  0.74 → 0.50 ms (1.12), 1.07 → 0.44 ms (1.13).
- **Rejected:** the value and each partial as separate IEEE sums through the lanes (N + 2 passes: slower than duals for
  plain θ and at 4 partials on 1.12); duals in the four-strike lanes (slower on 1.12, mixed on 1.13).
- **Status:** active; the workaround stays even if #65855 is fixed (the plain-t recurrence is cheaper on both).

## D-022 (2026-12-21, #148, #141) `CosMethod(ε)`: the tail of the price alone, and a gradient tolerance on the series

- **Decision:** the tail probability of `CosMethod(ε)` is `ε / (4P)`, without the `1e-14` floor (at most `1e-4`).
  `gradient_tolerance = ε_g`, opt-in, sizes the series for the relative first derivatives `θ ∂V/∂θ` too: a term is weighted
  by `u + 2|ψ(u)|`. `CosMethod(N)` keeps its `1e-14`.
- **Why:** the error of a derivative splits into the range, `∂(V - V∞)`, and the series, `∂(V∞ - V_N)`. Measured with
  ForwardDiff against `CosMethod(2^14; tail = 1e-16)`, relative derivatives in S0, r, d and every parameter, ten models
  (Black Scholes, the five `model_cases`, Heston at the DAX optimum, Variance Gamma, NIG and Kou with heavy tails), T from
  0.01 to 5 (not the heavy Variance Gamma at 0.1, whose reference has not converged), vanilla and binary smiles, ε from 1e-4 to 1e-9. Range at the tail `ε / (4P)`: at most 1e-3 ε in the first
  derivatives, 0.17 ε in the second (the series leaves 25 ε and more there). Series sized for the price: 0.3-55 ε in the
  first derivatives, about `u*` times the error of the price, whatever the tail. So the floor bought nothing and cost
  5-60 % of the terms; and the gradient needs terms, not range. With `ε_g = ε` the first derivatives err by 0.006-0.16 ε, for
  0.5-1.2 times the terms of `CosMethod(ε)` with the floor (1.6 on the heavy Variance Gamma).
- **The range terms on their own:** `∂(V - V∞) = A + B`, `A` the mass outside weighted by the score, `B` the motion of the
  ends through the folding map of the periodic extension. On Black Scholes (quadrature) they nearly cancel: at a tail of
  1e-4 `A_σ = 3.451e-3`, `B_σ = -3.442e-3`, sum 9e-6; at 1e-10 2e-9 each, sum -2e-11. A bound of `B` alone (PR #152,
  10-20 times `|B_σ|`) cannot size the range, and the sum is too small to need it.
- **Rejected:** the gradient tolerance by default (as many terms as before, and an error on Variance Gamma at short maturities,
  where `Σ u |φ(u)| / u²` converges too slowly though the price does); a bound of `B` in `src` with no caller.
- **Consequences:** an estimate, not a certificate: the weight is the size of `θ ∂ψ/∂θ`, not a bound for every model, and the
  series tail is a quadrature. A certified bound is #151.
- **Status:** active; supersedes the tail floor of D-016. Its tail `ε / (4P)` is superseded by D-030.

## D-023 (2026-12-22, #155) `CosMethod` smiles: one range per strike, of one width

- **Decision:** every strike of a smile has the range `[a, b] + log(S0 / K)` it would have alone, instead of the union over the
  strikes. The width `W` is the same, so the frequencies and the cosine coefficients of the density are shared; the strike
  enters through the length `l_j` of the range where the put pays, as the point `θ_j = π l_j / W` of one cosine series with
  shared coefficients, plus a sum common to the smile (formulas at the top of `cos.jl`). `l_j` is clamped to `[0, W]`, so one
  formula, continuous in the parameters, covers strikes below and above their range. `CosMethod(ε)` sizes `N` on the range of
  the largest strike, whose envelope times the strike bounds those of the others.
- **Why:** the union widened the range by `log(K_max / K_min)`, and `N` grows with the width. Terms of `CosMethod(1e-6)`, 13
  strikes from 70 to 130, T = 0.02 / 0.1 / 0.5 / 2: Black Scholes 53 → 20, 36 → 20, 28 → 21, 25 → 21; Variance Gamma 454 → 246,
  59 → 37, 31 → 24, 26 → 22; Heston 58 → 22, 60 → 36, 87 → 71, 89 → 80; Kou with rare up jumps 3% fewer. Errors below
  0.22 ε in 192 cases (eight models, four maturities, ε = 1e-3, 1e-6, 1e-9, vanilla and binary). The rounding floor is the
  former one: 1e-12 or less against `LewisMethod(1e-12)`.
- **Time** (2026-12-22, Xeon 2.30 GHz, one thread, 13 strikes, T = 0.1, minima in μs, before → after): Heston, fixed form of
  `CosMethod(1e-6)`, price 11.8 → 8.7, gradient in 8 inputs ForwardDiff 44 → 31, Mooncake 51 → 31, Enzyme forward 45 → 27 and
  reverse 31 → 28, Zygote 280 → 259; at 256 terms, price 38 → 31, ForwardDiff 143 → 123, Mooncake 184 → 149. Black Scholes at
  256 terms 12.5 → 6.6, ForwardDiff 47 → 32. The coefficients are real (one `cos` per term, no `sincos` of a phase).
- **FinancialCalibrator.jl#66**, Heston on DAX (104 quotes, 8 maturities): `CosMethod(75; tail = 1e-5)`, the terms of QuantLib's
  `COSHestonEngine(model, 12, 75)`, errs by 3.3e-3 in price (QuantLib 8.3e-3; 1.1e-2 with the union) and calibrates in 17 ms.
- **Derivatives:** the ends of the range of a strike follow S0 and K (the union took the extreme strikes as constants, and a
  function for them is gone); the coefficients depend on neither, so ForwardDiff's delta of a smile has dual points only
  (a method of `clenshaw_exp_sums_parts`: two plain smiles).
- **Rejected:** the intrinsic value for a strike above its range (QuantLib): it jumps when a calibration moves the range across
  a strike, and the call it drops is not bounded by the tail probability, as the periodic extension of the put is (D-022).
- **Status:** active; supersedes the constant extreme strikes of D-016. The GPU path (`cos_put_device`) is
  checked on the CPU outside `SerialMode` and by the GPU suite. At the same terms, on an MX150 (2026-12-22, 101 and 1001 strikes,
  256 and 1024 terms, medians of alternated processes, over 0.11.1): prices 0.75-0.83 for one option and 0.79-1.04 for smiles,
  ForwardDiff 0.81-1.07, Zygote 0.92-1.13 for one option (two runs, noisy) and 0.99-1.19 for smiles (four runs, #160).

## D-024 (2026-12-22, FinancialMonteCarlo.jl#94) Pricing plans: the exponent of a Lévy model shared by the maturities, the sizes of a tolerance kept

- **Decision:** the methods with a given grid and those with a tolerance specialise the plans of FinancialMonteCarlo
  (`init`, `solve`, `with_model`, `with_market`, `widen!`). The structure (nodes, weights, FFTW plans, the sizes chosen
  from a tolerance) is a constant for every back-end; the values are the exponent at the nodes for a maturity of 1. `pricer` and
  `solve` call the same kernels (`lewis_price`, `carr_madan_price`, `carr_madan_lewis_price`), which take the exponent as an argument.
- **Why:** a surface evaluated the exponent of a Lévy model once per maturity, where it is `T ψ₁` on the same nodes: 1.4-2.8x
  faster prices and 1.2-2x faster gradients on nine maturities. `CosMethod(ε)`, `CarrMadanMethod(ε)` and the others chose their sizes at
  every price: 2.3-3.2x (COS) and 9-19x (Carr-Madan) faster on Kou, NIG, Merton and Heston. The table is in `methods.md`. FinancialCalibrator
  had the second part in an extension of its own.
- **Consequences:** a price on a plan is equal to that of `pricer`, not only close, while the sizes are those of the same parameters;
  at others `widen!` restores the tolerance. The sizes are chosen at the first price, because they need the maturity and the strikes: a dictionary behind
  a lock, a zero-derivative function for every back-end. A `RealTransform` stands for the length in `brfft_mod`, in every
  extension.
- **Rejected:** `T ψ₁` inside `pricer` (one maturity: nothing to share); one COS range for
  every maturity (as many terms as the longest maturity asks at the shortest's decay).
- **Status:** active. The models that share their exponent were a list here until FinancialMonteCarlo 0.12.4, where Heston and the mixture are no
  longer a `LevyProcess` (its #145): now it is that type, as for the exponent at `T`.

## D-025 (2026-12-23, FinancialCalibrator.jl#88) The optimum of the Chernoff bound moves with the parameters, to first order

- **Decision:** with dual numbers the end of a range is `t(s*(θ); θ)`, where `s*` carries its first derivatives (`bound_at_optimum`): `s*` solves
  `g(s; θ) = L`, so `ds* = -∂θ g / g'(s*)`: one evaluation of the exponent with dual numbers and two on the values for the slope `g'`
  (`polished_optimum`, constants). The steps are scaled to the distance from the exponential moment bound, which `chernoff_optimum_and_bound`
  returns, and the root is first brought closer where the step of the search was too long for that distance. Floats keep the `s*` of the search.
- **Why:** D-016 holds `s*` constant, exact for the first derivatives because `t'(s*) = 0`. The second ones lack
  `-(∂ₛ∂θ t)² / ∂²ₛ t`. The price depends on the range as far as the series has not converged, and there the Hessian of a calibration loss was wrong:
  NIG on DAX with `CosMethod(256)`, a negative eigenvalue and sensitivities off by about 100%.
- **Consequences:** one level of dual numbers is enough, whatever differentiates the other; two reverse modes on floats keep the constant
  optimum. The error of `ds*` enters squared. Prices bit for bit the same.
- **Where the slope is rounding (#168, 2026-12-24):** `s*` stays constant (`resolved_step`). 0.11.5 divided by any slope: in `Float32` it could be negative or zero, and
  the range with dual numbers was then not that of the floats (8 of 5000 random Heston models beyond 1%, up to 1.6 times the width; one Merton `NaN`). Against `Float64`, the gradients of
  the range in `Float32` are off by more than 10% as rarely as with a constant `s*` (Heston 29 and 31 of 8000, against 29 and 29; 0.11.5: 91), and their median error is 1.4e-5
  against 1.4e-4 (second derivatives 0.03 against 4). A stricter slope or step gained nothing.
- **Found by the tests:** close to the bound (NIG at a week, 1.5e-6 relative) `∂²θ t` and the missing term are 4e7 and leave 1e2, so a `t'(s*)` of
  1e-6 times the second derivatives of the Newton step gave an error as large as the result, checked in BigFloat; and a step `sqrt(eps)` for the slope is below the noise
  of Heston's `g` (0.5% on the sensitivities with `CosMethod(256)` on DAX).
- **Rejected:** the term `-(δg)² / (2 s² g')` added to `t` at a constant `s*`: the errors of `∂θ g` and `g'` enter linearly there; subtracting what is left of
  `t'(s*)`: it corrects the first derivatives for the tolerance of the search, and without it those of Heston were noisier; differentiating the search
  (tens of evaluations with duals).
- **Status:** active; completes D-016.

## D-026 (2026-12-24) The benchmarks run with AirspeedVelocity.jl

- **Decision:** `benchmark/benchmarks.jl` defines `SUITE`, and AirspeedVelocity.jl's GitHub action compares it with the default branch on every
  pull request, in one comment. The same layout and the same workflow file in every package of the author. The scripts whose numbers are in the
  docs or in the references stay in `benchmark/`, run by hand.
- **Why:** the packages had five runners of their own, each to be fixed by hand. An established library replaces them (the author's choice, 2026-12-24).
- **Consequences:** one process for the whole suite (about 7 GB) instead of one per part; `CarrMadanMethod` is timed at `Npow = 14`, not 18, whose median followed the garbage
  collector (#162); each version is measured once, in one process, on a shared runner, so a ratio beyond 20% is measured again in
  alternating processes before it is believed (rcalxrc08/FinancialFFT.jl#162). No timings on the pushes to the default branch.
- **Alternatives:** a package of the author with alternating processes (one more repository); identical scripts copied in every package.
- **Status:** active

## D-027 (2026-12-25, #166) One list of the constants for differentiation

- **Decision:** `CONSTANTS` in `src/01_hooks/constants.jl` (included last) names every function whose result is a constant for differentiation. The
  extensions of Enzyme and Mooncake define their rules in a loop over it. What a back-end leaves out is in `NOT_CHAINRULES`, `NOT_ENZYME` and `NOT_MOONCAKE`,
  with the reason. The `@non_differentiable` of ChainRules stays next to each function (D-013), and the suite `constants` compares the marks, the list and the
  rules.
- **Why:** three lists by hand (41, 36 and 10 functions, 9 in all three), and nothing said which differences were meant. A missing entry can give a wrong
  derivative without an error, or cost time without one: `fft_grid` and `quadrature_grid` were not constants for Mooncake, which differentiated the
  choice of the grid and dropped the result.
- **Mooncake for any arguments:** its rules were one per signature, now `Tuple{typeof(f), Vararg}` for every constant but `v_value_mod`. Heston and Variance Gamma,
  every method, smile and option, both modes: the errors against ForwardDiff are the same. Gradient of a Heston smile of 11 strikes (Julia 1.13, Mooncake
  0.5.81, alternating fresh processes): `CarrMadanMethod(1e-4)` 6.0-7.0 → 1.0 ms, `CarrMadanLewisMethod(1e-4)` 6.4-7.0 → 0.9 ms, `LewisMethod(1e-6)`
  0.39-0.41 → 0.26 ms, the others unchanged within noise; `CarrMadanMethod(1e-4)` compiles in less than half the time.
- **Consequences:** a new constant is a mark and a name in the list; without the name the suite fails. Enzyme gets one rule more, `cos_fixed_method`.
- **Alternatives:** the marks of ChainRules from the list too (`f(::Any...)`): they would be away from the functions, where they say why; the
  exceptions in the extensions, away from the list.
- **Status:** active; completes D-013. A macro shared with the other packages (point 3 of the issue) would go to FinancialMonteCarlo.

## D-028 (2026-12-26, FinancialMonteCarlo.jl#94) A plan keeps the part of Heston's exponent without the maturity, and the optima of the COS range

- **Decision:** the values of a plan on a given grid are, for Heston, `γ`, `β`, `v0 α` and the two limits for a long maturity, `log((γ + β) / 2γ)` and
  `v0 α / (γ + β)` (`HestonGridValues`). `exp(-γT)` is dropped where it is below `eps e⁻⁴`, in `pricer` too. A plan of `CosMethod(ε)` keeps, with the sizes, the optima
  of the range at the first price (`CosPlannedTerms`, `KeptOptimum`), where the searches at other parameters start.
- **Why:** D-024 left Heston with a gain of 9% at most. The square root is free of `T`, and most nodes of a grid have `exp(-γT)` below rounding, where the
  logarithm is too. The two searches of the range took 35-42% of a `CosMethod(1e-6)` price on a plan in Variance Gamma, NIG and Merton. Timings in `methods.md`.
- **Consequences:** `pricer` and the plan run the same operations in the same order, so their prices stay equal bit for bit. Carr-Madan keeps the values at the damping
  given; at a maturity where the moments of Heston cap it, the exponent is computed as before. The kept optima never change the result beyond the tolerance of the
  search: a step that does not converge, or ends below the lower end `s_min`, runs the whole search. The first version did not check that end, and
  the range differed by up to 4% from that of `pricer` (Kou at long maturities), found by a scan of random parameters.
- **Rejected:** Brent's method from a bracket around the kept optimum: 8-13 evaluations for both tails against 4-8 of the secant steps and 8-17 of the whole search. The kept
  optimum used as it is, without a step: a valid bound, but a wider range, whose derivatives with dual numbers (D-025) would not be those of the floats. The optima kept for `CosMethod(N)`, where
  the searches are 7-12% of a price. The nodes and the weights of the Carr-Madan tolerance plans: 5% at most. A density per maturity: a calibration prices
  each maturity once per model.
- **Status:** active; completes D-024; the part on Heston replaced by D-039

## D-029 (2026-12-26, #99) A control variate on top of any method, two prices on the same nodes

- **Decision:** `ControlVariate(method; reference)` prices the model and the reference with `method` on the same nodes and adds the difference to the
  closed form of the reference, from FinancialClosedForms.jl. It knows no method; `difference_method` lets one choose its nodes for the difference. The default
  reference is Black–Scholes with `σ² T = -8 log E[(S_T / F)^(1/2)]`, which exists for every model.
- **Why:** about a third of the terms of `CosMethod(ε)`, from `exponential_moment_bound` alone, so a model of a user has it too (the author's request: no
  bound specific to a model). The Lewis function of the log-strike decays like `exp(-|k| / 2)` because of the payoff, and that part is common to the two models.
- **Consequences:** a one-off price is usually slower than with `CosMethod(ε)` (the choice of the nodes): it is for the plans. A model that declares no bound gets the step of `LewisMethod(ε)`. The Float64 floor does not move (the first aim of #99). COS gains nothing.
  Binaries use FinancialToolbox's `blsbin`, which FinancialClosedForms does not have. The mixture and the shifted models can be references once they have an exponent here (#82).
- **Rejected:** a wrapped model whose exponent is `log(φ - φ_ref)` (no derivative where the two are equal, and the constant terms of each method to undo); kernels that sum
  `φ - φ_ref` in one pass (up to 40% faster, code in every method); choosing the nodes by comparison with a fine grid (fewer still, from `ψ` alone, but far off at strikes in between);
  finding the moments from `ψ` on circles (`state/2026-12-26-fewer-terms.md`: works, 110 μs a side).
- **Status:** active.

## D-030 (2026-12-26, #174) `CosMethod(ε)`: the range from the cost of the mirrored paths

- **Decision:** each end of the range of `CosMethod(ε)` is where a Chernoff bound of the error of the periodic extension is `ε / 4`, with the payoff inside the bound,
  instead of the strike for every path outside. The end is kept as a tail probability, one a side (`CosMethod(N; tail = (lower, upper))`), so the range stays a Chernoff bound with
  its derivatives (D-016, D-025). With a gradient tolerance `ε_g` the range uses `ε_g / 2L`, `L = log(4P / ε_g)`.
- **Why:** the series mirrors a path outside back into the range. On the right the put and its mirror are both 0 up to `2b - log(K / S0)`; on the left they differ by
  `2 S0 e^a sinh(t)`. Terms, medians of 400 random cases a family (nine of six models, T from 0.02 to 5, ε from 1e-7 to 1e-2): 15-35% fewer for vanillas, 0-25% for
  binaries. No price above 0.31 ε in about 6400 cases.
- **Derivatives** (S0, r, d, T, 9-40 cases a family): without a gradient tolerance as before, medians 0.4-4.7 ε against 0.4-4.8. The range alone, below 0.05 ε before for vanillas, now
  leaves up to 7 ε, which `gradient_tolerance` has to cover: with `ε_g = ε` at most 0.29 ε, where the reference has converged. This replaces the tail of D-022, not its series.
- **Cost:** two more searches, 2-7 μs. One price of a smile of 8 strikes is 5-20% slower on most models, a price that reuses the choice up to 20% faster: the gain is in the plans, the fixed forms
  and many strikes.
- **Rejected:** the same rule on the characteristic function of the model minus Black–Scholes (a control variate, #99): the tails and the last terms are those of the model, no fewer terms;
  a Fourier series on the same range (4-30% fewer terms in hindsight, a second expansion to maintain).
- **Consequences:** the range of a binary smile depends on its smallest strike too, so its `N` is no longer that of its last option (D-023); that of a vanilla smile still is.
- **Limits:** fewer than 3.5 finite negative moments (heavy lower tails) keep the cost of the strike on that side. A model without `exponential_moment_bound` is trusted, as before.
- **Status:** active; supersedes the tail `ε / 4P` of D-022.

## D-031 (2026-12-26, #160) Reverse rules of whole formulas outside `SerialMode`

- **Decision:** outside `SerialMode` the exponent of Heston (`heston_exponent_values`) and the smile of the COS methods (`cos_smile_put`) have one ChainRules rule each, for the
  whole formula, and `phased_cos_sum` has its cotangents two a pass. The exponent computes the value and its closed-form partials in one broadcast and the six cotangents in one reduction;
  the smile takes two reductions over terms × strikes. Two real sums share a pass as the parts of a complex number. A sum over an axis reduces the lazy broadcast
  on the device (`lazy_sums`), except for dual numbers. The frequencies of `phased_cos_sum` are constants: it serves Lewis only.
- **Why:** on a small GPU the time of a gradient is the number of kernels, not their work. A Zygote gradient of a Heston smile with `CosMethod` launched 133, most of them
  the steps of the exponent and one per argument in the pullbacks; now 32 (`LewisMethod` 118 → 47). MX150, 101 strikes, Float32: 6.9 → 1.9 ms (256 terms), 7.0 → 2.1 ms (1024);
  Float64: 6.8 → 2.0 and 7.1 → 2.4 ms; `LewisMethod(400, 4001)` 5.2 → 2.0 ms. The same rule of the exponent serves the CPU: Heston gradients with Zygote take 0.5-0.85 of the time.
- **Consequences:** a change of the formula in `heston_exponent` or `cos_smile_put` needs the same change in its rule; the suites `multiple_options` and `gpu` (Heston smiles in Float32) compare them
  with ForwardDiff, inside and outside the range. The gradients of the other models still take the generic rules of their broadcasts (34-54 launches with `CosMethod`).
- **Rejected:** a forward formula with several sums in a tuple, or the reduction of a lazy broadcast for dual numbers: ForwardDiff up to 1.6 and 2.9 times slower. One pass with every cotangent
  of the smile in a tuple: slower than two passes of complex numbers.
- **Status:** active; replaces the Zygote part of D-018.

## D-032 (2026-12-27, #185) A plan grows to the required sizes and a margin

- **Decision:** `grid_union` takes the required sizes with a margin: 1/32 of the range, of the inverse spacing (Lewis) and of the terms (COS), an eighth of each tail (COS). `covers` has none, so
  what it accepts meets the tolerance. The FFT grids get no margin, since a required grid has no spare nodes and the next length is twice as long: where the
  required grid covers the chosen one it is the union as it is.
- **Why:** a calibration checks its plan at the optimum, before and after its polish, and starts again where a size is short. Since D-030 the tails follow the parameters, and the
  union of the exact sizes was short at the next point by one term or by the last digits of a tail. Over 300 random pairs of models, a plan that had grown asked for more after a relative step
  of 1e-12 in 52% of the cases with `CosMethod(ε)` (0% in 0.11.5), 53% with `ControlVariate(LewisMethod(ε))`, and in 14% with `LewisMethod(ε)` and `CarrMadanLewisMethod(ε)`, at the same point too, from the
  rounding of the union; now 0% for steps up to 1e-3. On DAX, six models and three optimizers with `CosMethod(1e-6)` (Variance Gamma 1e-4): 16 restarts within 1% of the last check, now none; NIG with `NelderMead()`
  260 losses, now 185 (118 in 0.11.7); the default first stage 1-5 losses fewer or the same. The optima are those of before, their losses within 1.5e-8.
- **Rejected:** a slack in `covers`: the sizes of the optimum could miss the tolerance. The constant tails of D-022 in the plans: the restarts go, and so do the fewer terms of D-030 (LBFGS up to 3 times the
  terms). A plan that does not grow where a trial point stays `Inf`, or that takes only the sizes of the optimum when a calibration starts again (both in FinancialCalibrator): fewer terms for NIG, but Variance
  Gamma with `NelderMead()` from 123 to 269 losses.
- **Limits:** `ControlVariate(CarrMadanMethod(ε))`, whose FFT sizes follow the parameters, still asks for more after a step of 1e-12 in 45% of the same cases: a margin needs the range before the spare nodes,
  which `FFTGrid` does not keep. A plan sized at the start of a calibration still grows at the extreme points that Nelder–Mead tries: the narrower range of D-030 cannot price some that the constant tail did, and
  the plan keeps their sizes (NIG on DAX: 7 times the terms of 0.11.5 over the calibration).
- **In Float32** the restarts that are gone had a use: some brought a search that had stopped in the rounding of the loss to its optimum. Variance Gamma and NIG on DAX, 320 calibrations with `CosMethod(1f-4)`: 5 ended more
  than 1% above the best loss, 19 with the margin alone, 9 with D-033 too. In Float64 none does. Release the two together.
- **Status:** active; completes D-024 and D-030.

## D-033 (2026-12-27) Variance Gamma and NIG in Float32: no difference from 1 at a real argument

- **Decision:** the exponents of Variance Gamma and NIG at a real argument are `log1p(-x)` and `x / (1 + sqrt(1 - x))` (`log_one_minus`, `one_minus_sqrt`, by dispatch on `Real`), and the
  exponential moment bound of both is the root of its quadratic in the form without a difference of close numbers. At a complex argument the formulas are those of before.
- **Why:** (1) the bound, `(sqrt(b² + 4a) - b) / 2a`, was off by up to 1.4e-3 (relative) in Float32 where `b² >> 4a`, a small `σ` next to `θ`. The search keeps only `sqrt(eps)` = 3.5e-4 below it, so it
  took the `sqrt` of a negative number: `CosMethod(1f-4)` threw a `DomainError` at 161 of 600 points of NIG (`σ` 0.02-0.05, `θ` -2 to -22, `κ` 0.1-10, `T` 0.07-3), now only where Float64 throws too. Calibrations in
  Float32 meet such points. (2) The drift is the exponent at 1, where `x` is of order `κσ²`: `log(1 - x) / κ` has an error of order `eps / κ`, which moves every price.
- **Measured** (2026-12-27, Float32 against Float64, error over a smile of 13 strikes in units of `eps S0`): 4000 random points per model with `CosMethod(ε)`, median and 90%, Variance Gamma 4.3 and 66 → 2.5 and 13, NIG 6.9 and 68 → 3.8
  and 24. Calibrations of the two on DAX in Float32 with FinancialCalibrator, 40 starts each, take as many losses as before within their scatter.
- **Rejected:** the same forms at a complex argument: the noise of the loss of a calibration stays the same within its scatter, and a complex `log1p` is one more function for every back-end.
- **Limits:** with a very small `κ` (1e-3) `LewisMethod` and `CarrMadanLewisMethod` still lose digits in their series.
- **Status:** active

## D-034 (2026-12-27, #189) No `@ignore_derivatives` block is left

- **Decision:** the seven blocks left by D-013 (the weights of `brfft_adjoint`; the range, the two lengths, the nodes, the check and the index of the stencil of the FFT density) and that of the CUDA
  extension are functions of `CONSTANTS`: `brfft_adjoint_weights`, `density_range` (shared by the two densities, before `cos_density_range`), `fft_density_length`, `fft_density_nodes`, `check_density_values`,
  `stencil_index`, `zero_on_device`. No exception for any back-end.
- **`zero_on_device`** is declared in the package without a method, and the CUDA extension adds the only one: the list cannot name a function of an extension, and the rules of Enzyme and Mooncake come from the list.
- **`check_density_values`** has an Enzyme rule, unlike the checks of the constructors, because it sums an active array. It throws under every back-end as before.
- **Why:** one way to write a constant, which the suite `constants` checks; Enzyme and Mooncake ignore a block, not a function of the list. Not speed: with Zygote 0.7.25 a block and its function take the same time
  (within 10 ns of 23 to 991 ns, one process), where 0.7.20 took ~2.4 μs a block.
- **Measured** (2026-12-27, Julia 1.13.4, Merton, minimum of three alternated fresh processes): the gradient of a log-likelihood of 1000 points with `FFTDensityInverter()`, of the log-density at one point and of a
  `CarrMadanMethod` price, with ForwardDiff, Zygote, Mooncake and Enzyme, take 0.96-1.02 of the time of before, less than the spread between rounds. Prices, densities and gradients are the same bit for bit.
- **Limits:** the CUDA extension was not run on a GPU.
- **Status:** active; completes D-013.

## D-035 (2026-12-28, #167) One type for a tolerance, and the sizing as the parameter of the supertype

- **Decision:** `Tolerance(ε, size_max, gradient_tolerance)` replaces `QuadratureTolerance`, `FFTTolerance` and `CosTolerance`; the given sizes are `FixedSize`. The sizing of a method is the parameter of its supertype,
  `LewisMethod{G, M} <: AbstractIntegralMethod{G}`. `fixed_size(method, model, und, zero_rate, payoff)` replaces `fft_grid`, `quadrature_grid` with a tolerance, `cos_tolerance_choice` and `fixed_method`. The pricers take a
  given size, and one `pricer` sizes every tolerance.
- **Why:** the plans listed the methods by hand (`ToleranceMethod`, `GridMethod`): a method that was not there took the default plan, with the right prices, and chose its size at every one of them.
- **`ControlVariate`** is `AbstractIntegralMethod{Sizing}`, and a plan reads the sizing of the method inside from its type parameter. The declaration of a struct cannot take the sizing out of `M`: it would need a third parameter,
  which changes the type and the `show` of a public method, and an `AbstractIntegralMethod{<:Tolerance}` whose `pricer` is ambiguous with that of the tolerances. A method without a `difference_size` keeps its tolerance inside and sizes every price, as before.
- **`CosPlannedTerms`** is what `CosMethod(ε)` becomes. It holds the optima of the range as found, for the price that asked for them (`TailOptimum`), or as a plan keeps them (`KeptOptimum`, D-028): a search
  from a kept optimum at every price would cost some evaluations of the exponent for the same bits.
- **`DensityGrid(N, M)`** is the given size of the density methods, in their field `grid` as in the others: #109 can add a `Tolerance` without a new type. `method.N` and `method.M` are `method.grid.N` and `method.grid.M`.
- **The type of the methods that a plan keeps** comes from inference, where there was one method of `fixed_method_type` for each: a new method would have to add its own.
- **Same numbers:** prices, sizes and gradients are those of before bit for bit, but the derivative in the rate of `CosMethod(ε)` with Enzyme in reverse mode, up to 4 ulps away: the compiler inlines the range
  elsewhere, and the adjoint sums its parts in another order. `@noinline` on `cos_range_and_terms` moved the ulps to other cases.
- **Rejected:** a `Tolerance` with a type parameter for each family, which would be three types again; `size_max` checked in `Tolerance` alone, since its unit is that of the method.
- **Status:** active

## D-036 (2026-12-28, #165) The Carr-Madan methods sum at the strikes with a non-uniform FFT

- **Decision:** `CarrMadanMethod` and `CarrMadanLewisMethod` evaluate their sum at the log-strikes with a non-uniform FFT of type 2 and a Gaussian (`src/03_utils/gridding.jl`: Dutt and Rokhlin 1993, Greengard and Lee 2004), in
  place of the six-point Lagrange interpolation of the FFT output (D-004). `brfft_mod` has length `4N` instead of `2N`, and 32 values around each strike are summed instead of 6 (16 in Float32).
- **Why:** the author keeps the two methods, and the interpolation was their weak point: its error depends on the log-strike step `π / A`, so `A` had to be 2 to 8 times larger than the integral needs, whatever `Npow`.
- **Accuracy** (Black-Scholes, Heston, Variance Gamma, NIG, Kou, Merton): at `(400, 12)`, where the interpolation erred by 1e-9 to 2e-5, 3e-12 or better. `CarrMadanLewisMethod(A, Npow)` has the prices of
  `LewisMethod(A, 2^(Npow + 1) + 1)`, the same nodes, to 2e-13. With a tolerance the errors are 0.13-0.3 ε, and the grids 2 to 4 times smaller.
- **Time:** with a tolerance the prices take 0.15-0.2 of the time on 13 to 101 strikes, 0.6-0.7 on 10 000 (Heston at 1e-6, 13 strikes: 1.13 to 0.22 ms), 0.3-0.6 with the plan kept, and the Zygote gradients 0.25-0.35, with a third of the
  memory. At a given `(A, Npow)`, where the FFT is twice as long, 1.06-1.2 on 13 strikes of Heston and Variance Gamma, 1.5 on Black-Scholes, whose exponent costs nothing. COS and Lewis as before (three alternating rounds, i7-8550U).
- **Two forms of the sum:** plain numbers of the host are summed by a loop, four interleaved Horner sums (0.78 ms on 10 000 strikes, where the broadcast took 3.3); the device, dual numbers and the reverse rules of Zygote and
  Mooncake take the broadcast. Enzyme differentiates the loop. `test/fft_parameters_test.jl` compares the loop with `LewisMethod` on the same nodes, the derivatives of every back-end
  compare the broadcast.
- **What it removes:** the bound on the interpolation error in `fft_parameters.jl`, the search of `A` by bisection, the strike grid that had to hold the strikes of a `ControlVariate`, the signs that centred the grid, the node of weight 0 at `A`.
- **At a given `(A, Npow)`** the prices change, by the error of the interpolation. Nothing in the interface does.
- **Rejected:** a wider Lagrange stencil on the same grid (its error on a frequency is a power of the step times the frequency: at `A / 2`, 12 points still miss 0.5% of the term); the chirp z-transform, which needs strikes equally
  spaced in the logarithm; a kernel of narrower support, and NFFT.jl, NonuniformFFTs.jl, FINUFFT.jl (`fft_utils.md`).
- **Status:** active; replaces D-004, and the part of D-011 on the strike step.

## D-037 (2026-12-29, #205) Every back-end takes the partials of the Heston exponent from one function

- **Decision:** `heston_value_and_partials` (D-031), so far the rule of Zygote, is also that of the other back-ends: Mooncake takes the ChainRules rules of `heston_exponent_values` and `heston_exponents`, ForwardDiff
  and Enzyme have a method and rules of the kernel `heston_exponent` at one node. ReverseDiff and the series keep the kernel.
- **Why:** the exponent is most of a Heston gradient: more than half of Mooncake's gradient of FinancialCalibrator's loss. Its value and its seven partials take one `sqrt`, one `exp` and one `log`; the back-ends differentiated each
  of the operations of the kernel, complex products and divisions of dual numbers included.
- **Time** (idle i7-8550U, Julia 1.13.4, a DAX surface of 99 quotes with `CosMethod(1e-6)`): the exponent of one maturity, gradient in the five parameters, ForwardDiff 28.9 to 16.8 μs, Mooncake 54.2 to 24.4, Enzyme in reverse mode 54.0 to
  23.8, in forward mode 31.1 to 24.9. The gradient of FinancialCalibrator's loss: 454 to 362 μs, 796 to 561, 752 to 535, 483 to 438. Zygote as before.
- **Mooncake** records a broadcast without a rule element by element. The pricers pass the arguments of the exponent as a broadcast not evaluated yet, to which no rule applies: an overlay evaluates it, in the code that Mooncake compiles only.
- **Zygote** has a rule of `heston_exponent` at one node too: `Zygote.hessian` runs its reverse pass on dual numbers, and it cannot differentiate the ForwardDiff method, which builds its result as a `Dual`. The Hessian of a price takes 17 prices.
- **ForwardDiff:** the method is for a model whose parameters are all dual numbers of one tag and one length, as `FinancialMonteCarlo` promotes them. Nested dual numbers go through it once for each level. Any other mixture
  takes the kernel, with the same numbers.
- **Enzyme:** plain numbers only; dual numbers inside Enzyme take the method of ForwardDiff, which it differentiates. A constant result (a derivative in the spot alone) has rules of its own: Enzyme does not fall back to
  the code of a function with a rule, and stopped with a `MethodError` without them.
- **Consequences:** a change of the exponent changes `heston_value_and_partials` too; `test/gradients_test.jl` and `test/enzyme_test.jl` compare every back-end with differences and with ForwardDiff.
- **Status:** replaced by D-039, which does the same for every model

## D-039 (2027-01-01, #182) One branch-free formula per model, and its derivatives for every back-end

- **Decision:** each of the seven models has its constants (`exponent_constants`), a formula with the functions of Base for one argument (`exponent_formula`), and `value_and_partials`: the value and the derivatives
  in the argument, in every constant and in `T`, without branches, on the functions of `BranchFreeMath` (FinancialToolbox 0.8.17). The grids take their value from the last one, and the rules of ChainRules, Mooncake, ForwardDiff
  and Enzyme their derivatives. The exponentials and the `sincos` of the elements of a grid are branch-free too (`exp_lane`, `sincos_lane`).
- **Why:** the loop over a grid now vectorizes. The `exp`, `log`, `log1p` and `sincos` of Base take one number at a time, and in Float32 they compute in Float64, so that Float32 gained little. And the five Lévy models and the
  mixture had no rule of their own (#182).
- **One argument keeps Base:** for a single number the branch-free functions are slower. The drift, the range and the search of the number of terms take one argument at a time. There Heston does not compute `exp(-γT)` once it has
  decayed (`heston_decayed`), which a grid cannot do without a branch.
- **The other numbers** (Taylor series, hyper-dual, dual and tracked numbers) take the formula with Base on a grid too. There every operation is expensive, and three that cost nothing for a
  plain number made Heston 1.1 to 2.7 times slower than 0.11.13: products with an `exp(-γT)` of zero (the formula returns before them), `sincos` where the cosine alone is used (`cos_lane`),
  a product with `T = true` (`times_maturity`). `@muladd` in Heston's formula was 10% slower with DualNumbers. With them, against 0.11.13 in two alternated runs, the time of a price or a gradient with these numbers is 0.9 to 1.1 times the old one, and down to 0.8 for Black-Scholes and ReverseDiff.
- **Time** (nine maturities of 12 strikes, minima of two alternated runs, i7-8550U, Julia 1.13.4, 0.11.13 → after, ms):

| | Float32, price | Float64, price | Float32, ForwardDiff | Float64, ForwardDiff |
|:--|--:|--:|--:|--:|
| `CosMethod(256)`, Black-Scholes | 0.091 → 0.050 | 0.132 → 0.071 | 0.252 → 0.081 | 0.317 → 0.140 |
| Merton | 0.171 → 0.082 | 0.254 → 0.128 | 0.765 → 0.238 | 0.885 → 0.353 |
| Kou | 0.138 → 0.069 | 0.314 → 0.109 | 0.858 → 0.458 | 1.047 → 0.603 |
| Variance Gamma | 0.274 → 0.087 | 0.354 → 0.129 | 0.672 → 0.280 | 0.721 → 0.297 |
| NIG | 0.183 → 0.074 | 0.238 → 0.114 | 0.657 → 0.278 | 0.763 → 0.343 |
| Heston | 0.466 → 0.145 | 0.604 → 0.259 | 1.024 → 0.774 | 1.415 → 1.039 |
| `LewisMethod(100, 2001)`, Variance Gamma | 0.974 → 0.296 | 1.199 → 0.454 | 2.338 → 1.058 | 2.520 → 1.369 |
| Heston | 1.768 → 0.383 | 2.025 → 0.713 | 3.917 → 1.566 | 4.600 → 2.442 |

- **The choice of a size** was 80-95% of a price with `CosMethod(1e-5)`, most of it the sum of the tail in `truncation_frequency_bound`, one exponent at a time. Its nodes are evaluated 16 at a time with the branch-free exponent, on the values of the
  parameters, without the partials of dual numbers: one smile of 12 strikes 1.4 to 2.9 times faster (Variance Gamma 50 to 18 μs in Float32, 89 to 36 in Float64), and the sizes are those of 0.11.13 in 7350 random cases, the methods of Lewis and
  Carr-Madan included. The roots of the Chernoff bounds stay one argument at a time: each step needs the one before.
- **A function given to `map`** on the components of a mixture is marked `@inline`: as a call it kept the loop scalar, 6 times slower.
- **The plans keep nothing of Heston's exponent any more** (the first part of D-028): evaluated at every maturity it is faster than with the kept values, 1.43 → 0.42 ms in Float32 and 1.75 → 0.70 in Float64 with `LewisMethod(100, 2001)`.
  A type, its rules and a second formula go away with it.
- **The reverse rule** keeps the derivatives of the grid in a matrix, a column for each: a loop that stores tuples does not vectorize, and for Variance Gamma and NIG it was slower in Float32 than in Float64 (52-65 against 33-42 ns per
  node; 13-16 and 31-39 with the columns). The device and the dual numbers keep the broadcast and its sum in one pass (D-031).
- **The real arguments have the rule too:** without it Zygote lost the types in Merton's exponential, and a whole gradient took 1.5 times longer.
- **Rejected:** SLEEFPirates.jl (23 packages to load, slower in both types, D-022 of FinancialToolbox); branch-free functions in the scalar calls; a second evaluation of the derivatives in the reverse pass in place of storing them: that loop
  vectorizes for two models of six.
- **Consequences:** a new model is its constants, its formula and its `value_and_partials`; `test/exponents_test.jl` and `test/enzyme_test.jl` check the derivatives with every back-end. The constants of
  `LogNormalMixture` are its weights and variances, as many as the components. The prices move by a few ulps.
- **Status:** active; replaces D-037, and the part of D-028 on Heston.

## D-041 (2027-01-02) The benchmark suite: every exponent in both types, and its gradient in every parameter

- **Decision:** about 100 rows in place of 170. Every model with COS and with a quadrature, in `Float64` and `Float32`; the methods on Black–Scholes only, where the exponent costs least; the gradients of every method, and of every model in all of its parameters.
- **Why:** on the past pull requests 28 rows never moved by more than 13%. No row was in `Float32`, and only ForwardDiff differentiated a model other than Black–Scholes: the work on the exponents (#182) was measured by hand. An hour for each pull request.
- **Status:** active

## D-042 (2027-01-02, #173, #151) `gradient_tolerance` weights a term with the slopes of the range and of the exponent, computed

- **Decision:** the weight `u + 2|ψ(u)|` of D-022 becomes the bound of #151 with numbers in the place of its envelopes: `CosGradientModulus`. For the spot, the two rates and each parameter of the model it takes the relative slopes of the width, of the distance of the drift, of the ends of the payoff and of `ψ(u)`, and the bound of the slope of the payoff coefficient. The largest over the parameters counts.
- **Why:** the old weight assumed slopes of the size of the quantities. In Kou with rare jumps down the end of the range moves much faster with `p`, and the derivatives erred by up to 9.9 times the tolerance (#173).
- **How the slopes are computed:** as the difference of the same quantity at `θ` and at `θ (1 - √eps)`. One formula for every model, that of a user included, and no derivative that is returned depends on it. Towards zero, so that a probability or a correlation stays in its domain.
- **Measured:** 2,715 random cases of the six models, vanilla and binary, `ε` from 1e-3 to 1e-6, against `CosMethod(2^14; tail = 1e-16)`: none above the tolerance, the worst 0.53 (Kou with `p` near 1, 4.4 with the old weight) and 0.24 elsewhere. The same terms: the median ratio is 0.98 to 1.00 for each model, the largest 1.27. Heston with `κ + λ < 0` too. The choice of the size takes 1.4 to 2.7 times longer (Black–Scholes 10 to 14 μs, Heston 40 to 108 μs); a plan makes it once.
- **Rejected:** the certified bound of #151, which needs an envelope of `|φ|`, `∂θψ` and `∂uψ` for each model, by hand, and for Heston holds only with `κ + λ > 0`. The derivatives of `value_and_partials` in place of the differences: they are in the constants of the formula and not in the parameters, and a model of a user has none.
- **Left as an estimate:** the sum of the terms is an integral on a grid, and the tolerance of the range is that of D-030.
- **Status:** active, replaces the weight of D-022

## D-043 (2027-01-02, #92) A surface on the device is one batch: every maturity in the same kernels

- **Decision:** in `CudaMode` the prices of a surface are two or three kernels, whatever the maturities, with a model of the package and every method but a `ControlVariate` (`src/05_methods/surface_batch.jl`). The terms of all the maturities are one flat list, and a maturity keeps the number of
  terms that its tolerance needs: no padding. One reverse rule for the whole surface, `surface_prices`, for Zygote and Mooncake. In `SerialMode`, with a model of the user and with a `ControlVariate`, one maturity after the other as before.
- **Why:** a kernel costs its launch, 10 to 30 μs, whatever it computes, and a loop launched about 12 for each maturity: a surface of 1920 quotes took as long per maturity as one of 99.
- **One series for every method:** a put is a function of a sum `Σ C_k exp(i (k + δ) θ)`, `θ` a multiple of the log-moneyness. A method is its nodes, the factor of its coefficients and what turns the sum into the put: a few lines each.
- **The sum is the recurrence of Clenshaw in Reinsch's form, in blocks of 1024 terms.** The recurrence has no sine for each pair of a term and a strike, and the blocks run in parallel: without them one series of 300,000 terms (Variance Gamma at a short maturity) took 40 ms.
- **The Carr-Madan methods have no FFT here.** The FFT saves a sum for each strike, and a surface has tens of strikes at a maturity; batched FFTs need the maturities grouped by length, a rule of their own and the sum of `gridding.jl`.
- **The CPU keeps the loop:** there is no launch to save, and the loops over a grid vectorize there.
- **`pricer` on a surface is the code of a plan without a structure, not a plan made for one call:** a plan prepares the FFTs of each length, which dual numbers do not use, and the Jacobians of the Carr-Madan methods on the CPU took 1.4 times longer.
- **The strikes have a rule of their own** (`flat_strikes`): Zygote's projection of a cotangent on the nested vector of ArraysOfArrays (1.5) does not compile on the device.
- **Scalar indexing is a setting of the user:** the extension of CUDA does not change it any more, the tests do.
- **Status:** active
