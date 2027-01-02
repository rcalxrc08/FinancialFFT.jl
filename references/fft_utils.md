# Stage 03: shared utilities

_Grids and float types, the FFT functions, Clenshaw, interpolation, payoff conversions (`src/03_utils/`: `types.jl`, `fft.jl`, `clenshaw.jl`, `clenshaw_smile.jl`, `phased_cos_sum.jl`, `cos_payoff_sums.jl`, `interpolation.jl`, `payoffs.jl`)._
(Layer 3 reference.)

## `brfft_mod` and the FFT plans

- `brfft_mod`: FFTW's complex-to-real `brfft` (CUFFT on the device, FFTA for other floats), with methods in every AD
  extension (components for DualNumbers, HyperDualNumbers, TaylorSeries; one batched `brfft` for ForwardDiff; a tape
  instruction for ReverseDiff; a primitive for Mooncake; a ChainRules `rrule` for Zygote, since the rule of AbstractFFTs
  builds its weights on the CPU). The adjoint is `brfft_adjoint`, `rfft` with weights 1, 2, …, 2, 1 (a PatternVector;
  an `rfft` plan can be passed). The Carr-Madan methods use it too (#43).
- Planning a real FFTW transform costs 38-114 µs (2^10-2^18), as much as a transform of 2^14: the extensions that
  transform several components (DualNumbers, HyperDualNumbers, TaylorSeries) share one `plan_brfft` (FFTW's or FFTA's;
  TaylorSeries writes into one output buffer with `mul_mod!`, FFTW's `mul!` or a copy for FFTA, which has no `mul!` for
  real transforms, and reuses one input buffer), the forward rules of Mooncake one plan for primal and tangent, and
  ReverseDiff keeps its plans (`brfft`/`rfft`) in the cache of the tape instruction, reused by a compiled
  tape; a single transform per call (Zygote, Mooncake's reverse rules, ForwardDiff's batch) has nothing to reuse. The
  ReverseDiff `brfft_mod` returns its `TrackedArray`, not a vector of tracked reals: the broadcasts after it are one
  instruction each (ReverseDiff 52-64% faster).
- A pricing plan (`05_methods/plans.jl`, D-024) keeps the FFTW plans of its length in a `RealTransform` (`brfft` and `rfft`,
  Float32/Float64 in `SerialMode`), which `brfft_mod` takes in place of the length: 26 → 3 µs at 2^10, 53 → 28 at 2^12,
  148 → 113 at 2^14. Every extension accepts it: those that transform components or tape use its plans; ForwardDiff's batch
  is another transform, planned by its length. FFTW and CUFFT plans of other modes and FFTA's are made at each call, as before
  (`real_transform` returns the length). An FFTW plan can run on several threads at once.
- The only transform of the pricers and densities is `brfft_mod` (the Carr-Madan methods since #43, the FFT density
  since #44); its overloads take vectors. The complex `fft`/`fft!` overloads of the AD extensions, `plan_fft_mod!`,
  `fft_mod!` and `InPlaceFFTPlan` were dead after #43 and were removed (2026-12-18; codecov showed them uncovered).

## Floating-point types (suite `types`)

- Prices keep the float type of the inputs. `float_type(x...)` (the promoted type of the `v_value_mod` of the inputs,
  `float`ed: no arithmetic on the values) is the type of grids and ranges, and `to_float_type(FT, x)` converts method
  parameters (`A`, `α`) to it.
- Avoid Float64 literals and `pi * N` (an irrational times an integer is a Float64) in setup code; use the constants of
  IrrationalConstants (`twoπ`, `invπ`, imported in `src/FinancialFFT.jl`), which take the type of the other operand,
  and rationals for other constants (`fft_parameters.jl`), converted to the float type once outside loops.
- FFTW handles Float32/Float64 only: other floats (BigFloat, DoubleFloats) are transformed by FFTA (#50; a dependency,
  loaded with `import FFTA`), through the same AbstractFFTs functions and plans (`fft`, `brfft`, `rfft`, `plan_brfft`),
  on any length; FFTW's methods are more specific, so Float32/Float64 stay on FFTW and `CuArray`s on CUFFT. FFTA was
  chosen over GenericFFT.jl (actively maintained, faster `brfft`, errors of 1-3 eps against 3-27): against the radix-2
  FFT it replaced, `fft` 1.3-2.5 times and `brfft` 1.7-3.6 times faster on Float16, Double64, BigFloat (2^10, 2^14).
  AD element types still reach the `brfft_mod` overloads of the extensions.

## Clenshaw recurrence

- `clenshaw_exp_sum` (complex coefficients as real/imaginary arrays, `Val(true)` for the real part only) and
  `clenshaw_cos_sum` (real coefficients) are shared by COS, Lewis smiles and `CosDensity` (its `density_value`, and its
  `density_array` of points on the CPU, through `density_array_points`). `CosDensityMethod` prices through its own
  `density_integral_price` (#106), so it has no `density_array` per mode (the two methods it had were dead, removed
  2026-12-18).
- A smile sums every strike through `clenshaw_exp_sums(c_re, c_im, θ, φ)` (#118, D-017): Re[exp(i φ_j) S(θ_j)], `φ`
  `nothing` for COS. One strike's recurrence is bound by the latency of its dependent FMAs, so on vectors of IEEE floats
  four strikes (`clenshaw_lanes`, fixed at 4 on every CPU measured, D-019) run in one loop over the coefficients
  (NTuple lanes), when they share the form (plain or Reinsch's);
  the others, and other number types, one at a time with `clenshaw_exp_sum`. Float64 sums bit-identical on Julia 1.13, within rounding on
  1.11 (the lanes' muladds fused differently), Float32 within
  a few ulps. Under ForwardDiff, dual points with plain coefficients (the delta of a COS smile, #155) are two plain smiles, S and
  ∂S/∂θ, in the lanes (extension). Reverse rules (ChainRules, Mooncake) reuse the per-strike pullback kernel, adding into the cotangents.
- The CPU callers (COS, Lewis smiles, `CosDensity`) start the recurrence at the last coefficient above `floatmin / eps`
  (`clenshaw_trim`, copies, once per series: views made the recurrence up to 30% slower in Float64; #96): the rest is zero after `exp_or_zero`. The threshold uses `floatmin`
  and `eps` of the type: `eps(v)` of a small value is subnormal, and dividing by it made the scan itself the slowest part
  (88 μs of a 137 μs single-option COS price in a first version).
- Near θ = 0 or π (`|cos θ| > 0.95`) they switch to Reinsch's form, on `d_k = b_k - σ b_{k+1}`: about 1.8 times slower
  per term (longer dependency chain), but on the Lewis coefficients, where `θ = h c` is close to 0 at the money, the
  plain recurrence errs by up to 1e-7 and Reinsch's by 1e-13.
- Both have ChainRules `rrule`s (#47): Zygote differentiated the element reads of their loops with a dense cotangent
  per read, O(N²) per call (26 s and 26 GiB for a COS smile of 101 strikes); the rules make one pass over `k`, with
  `cos kθ`, `sin kθ` by rotation refreshed every 32 terms, giving the coefficient cotangents `(ā + i b̄) e^{-ikθ}` and θ̄
  from the plain sums of `S' = Σ i k c_k e^{ikθ}` (no second recurrence). Zygote uses them; Mooncake runs their kernels
  (`clenshaw_exp_sum_pullback!`, `clenshaw_cos_sum_pullback!`, which add into its tangents with `Val(true)`) in rules of its
  own (#111). The pullback is real
  and fully `@muladd` (#72; `d = d - k * (…)`, since the macro does not fuse `-=`): measured 2026-11-22 (Julia 1.13.4,
  Windows laptop, old and new in one process) 14-26% faster on real series, 0-14% on complex ones, n = 257 and 2048.
  The `@muladd` of the Lewis binary coefficients measured 3% slower at n = 2048 and was not kept. The real series of
  `clenshaw_cos_sum` has its own pullback, `clenshaw_cos_sum_pullback`, without the imaginary terms (#74): 4-14% faster
  than the complex one with zero imaginary part (n = 65-2049, interleaved in one process). The other real multiply-adds
  (#100) were measured one kernel at a time, old and new interleaved in one process: fused where not slower
  (the scalar, once-per-price conversions; the FFT grid; the
  range helpers), plain where `@muladd` measured slower (the Lewis binary integrand, the Lewis smile conversion,
  the parity of the put and the smile `call_to_put`).

## The sum of the Carr-Madan methods at the strikes

`gridding.jl` (#165, D-036): a non-uniform FFT of type 2 with a Gaussian, exact to rounding at any log-strike, in place of the six-point Lagrange interpolation of
the FFT output (#39, #88). The mathematics is in `docs/src/error_control.md`, "FFT and the sum at the strikes". What to keep:

- The coefficients times `gridding_weight` (constants, with the other weights), `N + 1` zeros after them (`gridding_padded`: written into one array, since Enzyme asks for runtime activity on a `vcat` with constant zeros, and by a loop on the host, since after `copyto!` Enzyme's forward mode may lose the tangent, #220), `brfft_mod` of length `4N`, then `grid_sum` at `log(K / S0)`. The grid starts at 0 and is periodic: no
  sign `(-1)^j` centres it, and a strike is never outside.
- `grid_sum_broadcast` gathers the `2m` values around each strike once, as a matrix with a row for each strike, and sums them by Horner's scheme in `exp(2a t)`, four columns in a broadcast. Measured on 99 strikes and 2048 points
  (i7-8550U, busy, 2026-12-28): 24 μs, one exponential for each weight 91-150. The remainder of the index is computed once for each strike: in the broadcast of the matrix it costs four times the rest.
- `grid_sum` of plain numbers on the host is a loop over the strikes with the four Horner sums interleaved: 7 μs on 100 strikes for 21, 0.78 ms on 10 000 for 3.3. The broadcast is for the device, dual numbers, Zygote and
  Mooncake; Enzyme differentiates the loop.
- `m` is 16 in Float64, 8 in Float32, from `eps`; it is even because of the blocks of four.
- A kernel of narrower support (Kaiser-Bessel, the exponential of a semicircle, 14 values in place of 32) has a singular derivative at the end of the support, where the spot falls.
- NFFT.jl, NonuniformFFTs.jl and FINUFFT.jl have no methods for the number types of every back-end.

## Payoff conversions

Everything but COS and the density pricers is priced as a call and converted with `call_to_put` (dispatching on
vanilla/binary/smile option types). COS and the density pricers expand the put and convert it with `option_from_put` (scale and parity in one broadcast): the
coefficients of a call grow like `exp(b)`, so a call needs the right tail under the share measure, which the range does
not cover and widening it would only trade for rounding errors.
