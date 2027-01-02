# Stage 05: pricing methods

_Dispatch, Carr-Madan, Carr-Madan-Lewis, the parameters from a tolerance, Lewis, COS, quadratures._ (Layer 3
reference.)

## Dispatch design

- Each method is a configurator struct subtyping `FinancialMonteCarlo.AbstractMethod` via `AbstractFFTMethod`
  (Carr-Madan, Carr-Madan-Lewis; use `fft`) or `AbstractIntegralMethod` (Lewis, COS; direct quadrature/cosine sums),
  `AbstractDensityMethod <: AbstractIntegralMethod` for the density methods (`src/01_hooks/abstracts.jl`).
- The parameter of these supertypes is the sizing of the method, its field `grid` (#167, D-035): a `Tolerance(ε, size_max, gradient_tolerance)`, one type for every method, or a
  `FixedSize`, whose numbers do differ: `QuadratureGrid(A, N)`, `FFTGrid(A, Npow)`, `CosTerms(N, tail)`, `CosPlannedTerms`, `DensityGrid(N, M)`. `AbstractIntegrationMethod{<:Tolerance}` is every
  method with a tolerance. `ControlVariate` is `AbstractIntegralMethod{Sizing}`: its size is that of the method inside.
- `fixed_size(method, model, und, zero_rate, payoff)` is the same method with the size that its tolerance gives, a constant for differentiation. The pricers take a `FixedSize`, and one `pricer` for
  `AbstractIntegrationMethod{<:Tolerance}` prices with `fixed_size`. A new method with a tolerance is a subtype with a field `grid`, a `pricer` for its given size and a `fixed_size`: the plans
  keep its sizes without more. A given size of a new type adds `covers` and `grid_union` for `widen!`, and `kept_grid` if a plan should keep its numbers in another type.
- `size_max` is in the unit of the size of the method (nodes, terms, the power of two of the FFT), so the constructor of the method gives its check (`check_nodes`, `check_npow_max`), its default and the
  name of its keyword, `N_max` or `Npow_max`.
- Pricing is `pricer(process, underlying, zero_rate, method, payoff)`, extending `FinancialMonteCarlo.pricer`, always with five
  arguments: the execution mode is a field of the method (FinancialMonteCarlo 0.6, #55), `mode` as a keyword of every
  public constructor (default `SerialMode()`), and the inner constructors take every field positionally, so that
  `FinancialMonteCarlo.with_mode(method, mode)` (`Accessors.@set`) rebuilds the method.
- The pricers and `density` read the mode with `FinancialMonteCarlo.execution_mode(method)` and move the payoff to the
  device of the mode with `FinancialMonteCarlo.to_mode` (a smile with host strikes runs in `CudaMode`, one with device
  strikes in `SerialMode`); the internal kernels keep a `mode` argument.
- Every method has one `pricer` for options and smiles (`FourierPayoff`): several strikes are priced through smiles,
  options with different maturities by broadcasting `pricer.`, and there is no `pricer` taking a vector of strikes or an
  array of options (#92 proposes surfaces in one call; a pricing plan shares the setup of the smiles of a surface).
- The methods only call `integral` on the rate and on the dividend, each a number or a curve, which works on
  FinancialMonteCarlo 0.7-0.9 (0.9: curves are `SVector`s and two curves no longer multiply, FMC#79, #81).

## Quadratures and accuracy floors (#88)

Every quadrature has a comment naming the rule and its order: the trapezoidal rule in Carr-Madan and Carr-Madan-Lewis
(half weight at `v = 0`, Simpson until #104), Simpson on `M` intervals in the density pricers
(`density_integral_price`), the rectangle rule of Lewis, the trapezoidal rule behind the FFT density, the trapezoidal
rule in `log v` of `fft_parameters.jl`; COS has none. The floors of the convergence figure are not from the Fourier
quadrature: Simpson with the default `M = 2^10` limits the density pricers to ~5e-10 (O(M⁻⁴)). The Carr-Madan methods have no floor of their own since
D-036: before, the interpolation in the strike limited them at a fixed `A`. Keep a comment on any new quadrature.
Quadrature weights come from PatternVectors.

## Carr-Madan (`carrmadan.jl`)

- Damped call transform, without intrinsic value: the undamped time value has a kink at the forward and decays like
  `1/v²`. The damping `α` is capped by `exponential_moment_bound`, and `A / 2^Npow` must be small with respect to it.
- The binary call is minus the strike derivative of the call: `α + iv` leaves the denominator, and the price is divided
  by `K`.
- Both Carr-Madan kernels transform `w .* exp.(ψ(…) .+ v_im .* c)` (#45): the factors that do not depend on the model
  (`dx/2`, the inverse of the denominator with one real division, `inv_denominator`, the weight of the sum at the strikes, `gridding_weight`)
  are floats even when the exponent is a dual, the drift is a phase in the exponent, and the real constant of the
  exponent (`-(1 + α) corr`, `correction / 2`) leaves the FFT for the scalar factor of the prices.
- Carr-Madan computes the weights in a loop of their own (`carr_madan_weights`, marked `@non_differentiable`), which
  measured faster. Measured on Merton against the previous commit: Carr-Madan 35% faster (price) and 19% (ForwardDiff).
- Both kernels take the trapezoidal sum on the whole line, a Hermitian vector given by its N entries on the nodes
  `0, dx, …, A - dx`, and evaluate it at the strikes with a non-uniform FFT (D-036, `fft_utils.md`): `brfft_mod` of length 4N, log-strike step `π / 2A`, and `grid_sum`. Its error is rounding, so
  `CarrMadanLewisMethod(A, Npow)` has the prices of `LewisMethod(A, 2^(Npow + 1) + 1)`, the same nodes (tested), and `A` is chosen for the integral alone. Before, `brfft_mod` of length 2N (#43, D-011) and six-point
  interpolation. A single complex FFT packing the even and odd outputs measured slower than `brfft` (reverse copies, interleave).
- `FFTGrid(A, Npow)`, the given size of the two methods with an FFT, is defined here.

## Carr-Madan-Lewis (`carrmadan_lewis.jl`)

The exponent is `lewis_exponent` of `LewisMethod`, the weights a loop of their own (`carr_madan_lewis_weights`, constant). The nodes are `complex(one_half, x)` with a float `one_half`: a `Rational` added
to a complex number in a lazy argument of the exponent (`1 // 2 + x * im`) makes it 2.3 times slower (Lewis uses a float
`one_half` for the same reason). Keep rationals out of complex lazy arguments. The binary call is minus the strike
derivative of the Lewis formula: one kernel, with `lewis_denominator` and `carr_madan_lewis_call` selecting the payoff.

## Parameters from a tolerance (`fft_parameters.jl`, #41, suite `fft_parameters`)

The derivations are in `docs/src/error_control.md`: keep it in step.

- `CarrMadanMethod(ε; α, Npow_max)` and `CarrMadanLewisMethod(ε; Npow_max)` choose `A`, `Npow` at pricing time, in
  `fixed_size`, marked `@non_differentiable`, with `A_min`,
  the aliasing distance through `ignore_derivatives_mod` (ReverseDiff would track the Chernoff bound, Mooncake would differentiate
  `A`): the parameters are constants on every back-end (tested).
- Truncation: `scale/π ∫_A^∞ |ψ(v)| dv`, the trapezoid in log v of `truncation_frequency_bound`, `≤ ε/2`, for both methods. The sum at the strikes is exact to rounding (D-036): the weight of the
  interpolation error, `L₆ θ⁶` below `A`, and its bisection are gone, and `A` is 2 to 8 times smaller.
- Aliasing (#104): the trapezoidal rule (weight 1/2 at `v = 0`, the integrand is even) has only the Poisson copies at
  the multiples of `2b = 2π/h` (the period of the sum in the log-strike), weight 1; the bound takes weight 2 on the copies at `±2b`
  (covering the rest) and `b_min = D_min / 2`. Simpson's weights, before, added copies at `±b` with weight `-1/3` and
  needed `b_min = D_min`: one more power of two, measured on six models (#104). Each side `≤ ε/4`, from closed forms (`G ≤ F0`, `≤ e^{-rT}`, `≤ K e^{-rT}`) or a Chernoff
  bound (`AliasingExponent`, minimised with `chernoff_optimum`, shared with the COS range).
- Then `Npow = ceil(log2(A_min b_min / π))`, `A = π 2^Npow / b_min`. Measured errors 0.13-0.3 ε on six models, both
  methods, T ∈ {0.1, 1}, ε ∈ {1e-6, 1e-9}, vanilla and binary (2026-12-28). At ε = 1e-6 the grids are 2 to 4 times smaller than with the interpolation: Heston 2^11 → 2^10,
  Variance Gamma 2^13 → 2^12, NIG and Kou 2^11 → 2^9.
- `LewisMethod(ε; N_max = 2^20 + 1)` (#48): `fixed_size` gives its `QuadratureGrid(A, N)` (`lewis.jl`); `quadrature_grid`, the call that the docstring documents, returns the pair `(A, N)`. Truncation: the same modulus and scale as
  Carr-Madan-Lewis (`lewis_error_setup`, the Lewis integrand on `1/2 + iv`), `truncation_frequency_bound` (no interpolation: the tail
  sum beyond `A`, one reverse cumulative sum over the nodes instead of the bisection of Carr-Madan), `≤ ε/2`. Aliasing: the rule is trapezoidal, copies at the multiples of `L = 2π/h` with weight
  1 and none at half the period; `lewis_aliasing_distance` with weight 2 (the first copy covers the geometric rest),
  `ε/4` per side, closed form for vanilla, Chernoff (γ = 1/2) on one side for binaries. `N = 2 ceil(A_min L_min / 2π) + 1`
  (odd), `A = (N - 1) π / L_min`. Measured 2026-11-26: errors 0.23-0.6 ε on Black–Scholes and the five `model_cases`
  (T ∈ {0.1, 1, 2}, ε ∈ {1e-5 … 1e-9}, vanilla and binary smiles); a BS smile at ε = 1e-9 takes N = 547 (60 μs) against
  `LewisMethod(600, 20000)` (2.4 ms), choosing the grid 93 μs (270 μs with the bisection of Carr-Madan, 30 sums of 2048
  terms; the modulus itself 45 μs); the low-variance Heston of #48 gets A = 2278
  (Heston's exponent decays only exponentially in v, slowly with a small variance).
- `CosMethod(ε; gradient_tolerance = nothing, N_max = 2^20)` (#48, #101, #148): `fixed_size` gives `CosPlannedTerms`, `N`, the two tails and the optima of the range (`cos.jl`), used as they are by the price that
  asked for them; `cos_range_and_terms` gives the range of log(S_T/S0) and `N`, its constants in `cos_bound_and_terms` (inactive for
  Enzyme), the range itself differentiated (#64, D-016). Series truncation: the terms are
  below `|φ(u_k)|` times `cos_payoff_envelope` on the range of the largest strike, which covers the smile (#155; vanilla
  `2[e^h √(1 + 1/u²) + e^a]/(1+u²)`, binary
  `2 min(L, 1/u)`), their tail beyond `u_N` estimated with `truncation_frequency_bound` (scale `K_max e^{-rT}`, or
  `e^{-rT}`), `≤ ε/2`, `N = ceil(u* (b-a)/π)`, at least 8. Range: `cos_tails` (#174, D-030), one tail probability a side, at most `1e-4`. The series with the whole `φ` prices the even `2(b-a)`-periodic
  extension of the put exactly, so the error of an end is the expected difference of the two payoffs beyond it, bounded by Chernoff with the payoff inside
  (`RangeErrorExponent`), `ε / 4` each; `chernoff_log_tail` turns an end into the tail whose bound is there, which keeps the range, its derivatives and the fixed
  form as they were. Before, the tail was `ε / (4 P)`, every path outside costing `P` (#138). Measured 2026-11-26: errors 0.03-0.19 ε
  (the envelope is looser than the Lewis modulus) on BS and the five `model_cases`, T ∈ {0.1, 1}, ε ∈ {1e-6, 1e-9},
  vanilla and binary, N = 46-214 at ε = 1e-9; the Kou DAX optimum of #101 gets N = 1456 at T = 1/6 (error 1.5e-10,
  where `CosMethod(512)` errs by 1e-2).
- `CosMethod(N; tail)` (`CosTerms(N, tail)`, `tail` a number or a pair `(lower, upper)`, `nothing` the `1e-14` floor scaled by the float type,
  `cos_log_tail`): a looser tail narrows the range of the fixed form, which keeps its derivatives (D-016). Heston
  smile at 96 terms: 2e-5 → 1e-7 with `tail = 1e-8`; FinancialCalibrator.jl#66, Heston on DAX: at 128 terms the implied
  volatilities err by 9e-6 with a 1e-8 tail, 3.4e-4 with the default (256 terms with the default: 7e-7). `cos_fixed_method` returns the fixed form
  that prices as `CosMethod(ε)` does at given parameters (the `N` and the two tails of `fixed_size`), bit for bit.
- `truncation_frequency_bound` (Lewis and COS) sums the terms from the largest frequency down, stops where the sum reaches
  `ε / 2` and skips blocks of 16 nodes between two negligible terms (2026-12-22): the same node as the sum of all 2048 in
  960 cases (ten models, T from 0.004 to 10, ε from 1e-2 to 1e-12, vanilla and binary, Float32 and Float64, with and
  without the gradient weight), with 149 evaluations of the exponent in the median and 743 at most.
  Since 0.11.14 the terms are evaluated 16 at a time (`trapezoid_terms!`), on the values of the model (`exponent_of_values`), so the loop vectorizes: 9-76 to 2.4-23 μs for `CosMethod(1e-5)`, the same sizes
  in 7350 random cases (D-039). A modulus must have no branch: `BranchFreeMath.sqrt`, `exp_lane`, nothing computed by Base's `exp` at each node. The timings of the
  choice above are from before. Carr-Madan still needs every term (its weight depends on `A`).
- `gradient_tolerance = ε_g` (#148, #173, D-042): `CosGradientModulus` takes the larger of a term and of `ε / ε_g` times the bound of its relative derivatives, from the slopes of the range and of the exponent, so one sum
  compared with `ε / 2` covers the price and the relative derivatives `θ ∂V/∂θ`; the range uses `min(ε, ε_g / 2L)`, `L = log(4P / ε_g)` (`cos_range_tolerance`, D-030).
- Open: #109 for the densities (#48 closed after its Lewis and COS parts).

## Pricing plans (`plans.jl`, D-024, suite `plans`)

`plan = init(method, model, und, zero_rate)`, `solve(plan, payoff)`, `with_model(plan, model)`,
`with_market(plan, und, zero_rate)` (FinancialMonteCarlo.jl#94) give the prices of `pricer`, bit for bit, through its kernels.

- **A given grid** (`LewisMethod(A, N)`, `CarrMadanMethod(A, Npow)`, `CarrMadanLewisMethod(A, Npow)`): `FixedGrid` keeps
  the nodes, the weights and the FFTW plans; the values are the exponent `ψ₁` at the nodes for a maturity of 1, for the
  models with an exponent linear in the maturity (`FinancialMonteCarlo.LevyProcess`: Black Scholes, Merton, Kou, Variance Gamma, NIG).
  Each maturity costs `T ψ₁` instead of logs and exponentials. The exponent of Heston and of the mixture is evaluated at every
  maturity (until 0.11.13 a plan kept the part of Heston's without the maturity, D-028, D-039). The nodes of Carr-Madan do not move with the maturity either: the damping of these models depends on their moments only.
- **A tolerance**, of any method (`AbstractIntegrationMethod{<:Tolerance}`) or of the method inside a `ControlVariate`: `SizedMethods` keeps the size that `fixed_size` chose for each (maturity, kind of payoff, extreme strikes) at the
  parameters of the first price, and the FFTW plans by length. The sizes differ by maturity, so no exponent is shared.
  For COS the optima of the range at the first price are kept too (`KeptOptimum`, by `kept_grid`), the start of the searches at other parameters (D-028, `range.md`). `ControlVariate(CosMethod(ε))` and the others without a `difference_size`
  leave the tolerance to the method inside, which sizes every price, in a plan as in `pricer`. The type of the kept methods comes from inference (`Base.promote_op`), as that of the elements of an empty
  broadcast.
  `widen!` checks them at the parameters of the plan and grows those that miss the tolerance, with a margin (`covers`, `grid_union`, D-032; moved
  here from FinancialCalibrator, #47, #55 there).
- `CosMethod(N)`, `CosDensityMethod`, `FFTDensityInverter`: the default plan, which calls `pricer`. Their frequencies
  `kπ / (b - a)` move with the range of each maturity: nothing is shared.
- A payoff whose floating-point type is not that of the plan is priced by `pricer`.

Nine maturities of 13 strikes at a new model, `pricer` against `solve(with_model(plan, model), surface)`, minima of three runs in μs
(2026-12-23, on 0.11.2, cloud container, Julia 1.13.5, one thread; `benchmark/benchmarks.jl` group "Plans"):

| Method | Variance Gamma | Kou | NIG | Merton | Heston |
|:--|--:|--:|--:|--:|--:|
| `LewisMethod(400, 8001)`, price | 2347 → 1172 | 2230 → 987 | 1520 → 1090 | 1451 → 897 | 4182 → 4150 |
| gradient (ForwardDiff) | 6386 → 3995 | 8133 → 4314 | 6404 → 3263 | 4104 → 2578 | 14795 → 14868 |
| `CarrMadanMethod(400, 12)`, price | 2815 → 1124 | 2532 → 923 | 1891 → 992 | 2097 → 891 | 4754 → 4398 |
| gradient | 7158 → 5280 | 11262 → 6005 | 8298 → 4620 | 8383 → 5428 | 20248 → 19106 |
| `CarrMadanLewisMethod(400, 12)`, price | 2647 → 1016 | 2394 → 848 | 1739 → 1054 | 1643 → 791 | 4434 → 4077 |
| `CosMethod(1e-6)`, price | 2340 → 2065 | 136 → 49 | 133 → 57 | 85 → 27 | 322 → 111 |
| gradient | 6970 → 6427 | 393 → 180 | 412 → 195 | 204 → 80 | 987 → 390 |
| `CarrMadanMethod(1e-4)`, price | 5272 → 1514 | 3762 → 235 | 3195 → 241 | 2843 → 151 | 4776 → 538 |
| `LewisMethod(1e-6)`, price | 14311 → 14517 | 246 → 152 | 274 → 186 | 156 → 107 | 650 → 444 |

With D-028, the same surface at parameters 5% away from those of `init`, 0.11.7 → after, minima of three alternated fresh processes each (2026-12-25, cloud
container, Julia 1.13.5, one thread, μs). "DAX" is `HestonProcess(3.36, 0.442, 0, 15.66, -0.512, 0.0746)`, "mild" `HestonProcess(0.3, 0.2, 0, 1.5, -0.7, 0.04)`,
where `exp(-γT)` decays at higher frequencies. `pricer` in the Lévy models, which the change does not touch, moved by 2% at most.

| Plan, nine maturities | price | gradient (ForwardDiff) |
|:--|--:|--:|
| `LewisMethod(400, 8001)`, Heston DAX | 4245 → 1752 | 15720 → 8713 |
| mild | 4364 → 2730 | 16003 → 13001 |
| `CarrMadanMethod(400, 12)`, Heston DAX | 4468 → 1749 | 18407 → 10912 |
| mild | 4538 → 2728 | 20200 → 14472 |
| `CarrMadanLewisMethod(400, 12)`, Heston DAX | 4216 → 1528 | 17834 → 10441 |
| mild | 4202 → 2482 | 17600 → 12552 |
| `CosMethod(1e-6)`, Variance Gamma | 36.7 → 27.9 | 93 → 73 |
| NIG | 30.9 → 20.5 | 96 → 81 |
| Merton | 26.5 → 19.4 | 88 → 83 |
| Kou | 112 → 106 | 452 → 425 |
| Heston DAX | 190 → 163 | 676 → 595 |

A plan for one smile costs as much as before or less. The gradient of the first row in the other back-ends, minima of two alternated processes, ms: Zygote 28.3 → 14.7,
Mooncake 30.7 → 17.4, Enzyme reverse 14.9 → 9.6 and forward 9.4 → 5.9.

## Lewis (`lewis.jl`)

Evaluates the exponent on the nodes `v >= 0` only (the integrand is even: `ψ(1/2 - iv) = conj ψ(1/2 + iv)`), with weight
2, 1 for the node 0 of an odd `N` (the weights of `lewis_nodes`), and uses the Clenshaw recurrence for smiles only
(`lw_integrate` with the mode; a single option keeps the broadcast, as cheap, reduced by `dot(weights, integrand)`:
PatternVectors' lazy `dot`, measured 2-10% faster than `sum(weights .* integrand)` on the price and most AD back-ends, none
slower, 2026-11-30). Outside `SerialMode`, on the GPU, a smile
is `exp(c_k / 2) Σ_j a_j cos(v_j c_k + b_j)` through `phased_cos_sum`, the kernel of COS: one `cos` per term and strike
(one strike per column through a lazy `transpose(x)`, not a `reshape`), everything real, with a ChainRules `rrule` (#107) that Mooncake reuses through `@from_rrule`: Zygote no longer differentiates the broadcast with dual numbers of 4 partials (kernel gradient 1.8 → 0.84 ms; a matrix form `A * c` with constant strike matrices was 1.6x slower on the price and was dropped), `lewis_amplitudes_phases`
(#46), with the nodes `v_j = v_0 + j h` and coefficients from `lewis_coefficients`; smiles return vectors in every mode.
Below about `eps(S0) ≈ 1.4e-14` its error alternates with `N` on a Float64 rounding floor (one ulp of the integral times
`√(S0 K) / π`, subtracted from `S0 e^{-dT}`): the convergence figure draws that floor as a dashed line (#40). `ControlVariate`
leaves it where it is: it subtracts two prices, not two integrands (#99).

## Control variate (`control_variate.jl`, #99, D-029, suite `control_variate`)

`ControlVariate(method)` is `method(model) - method(reference) + closed form`, both on the method that `difference_method` returns (that of `difference_size`, with what the two models share): the given one by default,
the nodes for the difference with `LewisMethod(ε)` and `CarrMadanMethod(ε)`, one damping for the two with `CarrMadanMethod`. A new method works without anything;
it adds a `difference_size` only if a difference needs fewer nodes. The closed form is FinancialClosedForms' `AnalyticMethod`, and `blsbin` for binaries,
which it does not have.

- **Sizes:** the truncation of Lewis on the sum of the two moduli (as many nodes as on the modulus of the difference, and it covers the
  derivatives of a model close to its reference); `CarrMadanMethod` on the modulus of the difference. The
  aliasing distance `difference_aliasing_distance` is one formula for the lines `Re z = 1/2` and `1 + α`, vanilla and binary.
- **Moments:** `moment_bound_declared` tells a declared infinite bound from the default `Inf`. The moments 0 and 1 are always finite and give the distance of `LewisMethod(ε)`.
- **Strikes further than the copies:** at short maturities the aliasing distance of a difference can be below the strikes. The sum of Carr-Madan is periodic and exact at any strike (D-036): nothing to check.
- **Terms** (random parameters, nine families of six models, ε in 1e-7..1e-2, 60-400 cases each, 2026-12-26), medians: Lewis 0.32-0.43 of `CosMethod(ε)` for vanillas, 0.38-0.51 for binaries;
  Carr-Madan (before D-036) an FFT 8-16 times shorter than `CarrMadanMethod(ε)`, 2-8 for binaries. At 3 strikes and 6 in between no price above ε, but one of Carr-Madan on a Kou model with
  a moment bound of 2.1, where `CarrMadanMethod(ε)` errs by 545 ε too (rounding); without a declared bound 2.5-8.5 times those of COS.
- **Fewest nodes in hindsight**, Heston, T = 1, error 1e-4: Lewis 208 → 13, Carr-Madan 256 → 32, Carr-Madan-Lewis 512 → 32, COS 29 → 29.
- **Time**, 13 DAX strikes, Heston, ε = 1e-2, 1e-4, 1e-6: 7.8, 9.4, 11.7 μs on given nodes against 13.8, 21.1, 31.6 for COS; choosing them about 50 μs (Carr-Madan 650), hence the plans.
  Whole prices, 11 strikes, ε = 1e-6 (2026-12-26, FinancialMonteCarlo 0.13, two runs), against `CosMethod(ε)` of 0.11.8: one-off, Kou 30-36 μs against 21-22, Heston 55 against 37-38,
  Merton 23 against 10, Variance Gamma 29-36 against 14-19; nine maturities with one plan, 54-64 against 110-127, 68-72 against 99-107, 34-36 against 16-19, 36-53 against 27-42.
  One-off time over that of `CosMethod(ε)`, T = 0.1 and 1, ε = 1e-4 and 1e-8, 2 to 101 strikes: Heston 1.3-1.7, Heston DAX 1.0-1.5, Merton 2.0-2.3, Variance Gamma 1.5-2.0,
  Kou 0.7-1.1 at T = 0.1 (187 and 438 terms of COS), 1.0-1.4 at T = 1.
  `ControlVariate(CarrMadanMethod(ε))` with the plan: 0.45-0.49 of the time of `CarrMadanMethod(ε)` on Heston, 0.2-0.3 on Merton and Variance Gamma, 1.3-1.5 on Kou.
  At equal real error instead of equal `ε` (nine maturities from 0.05 to 3, 11 strikes, plans, 2026-12-26, one run), `ControlVariate(LewisMethod(ε))` takes 0.77-0.88 of the time of
  `CosMethod(ε)` on Heston, 1.04-1.20 on Kou, 1.34-1.59 on Merton, and 0.24-0.5 on Variance Gamma below 1e-3, whose shortest maturity needs many terms. Both err by about 0.15-0.3 `ε`. The real error of
  `ControlVariate(CosMethod(ε))` is 0.8-1.7 times that of `CosMethod(ε)`: no looser tolerance to gain there.
  Count the terms of Lewis as `(N + 1) ÷ 2`: its `N` nodes are symmetric and half of them are evaluated.
  A kernel that sums the difference in one pass was up to 40% faster and needed code in every method: dropped.

## COS (`cos.jl`)

- Range from `src/02_range/` (`range.md`), one per strike, all of the same width `W` (#155, D-023; derivation at the top of
  `cos.jl`). The density starts at the same distance from the beginning of its range for every strike, so the frequencies and
  the density coefficients `g_k` are shared, real, and free of S0 and K; the strike enters through the length `l_j` of the
  range where the put pays (`cos_payoff_length`) and its end `h_j` (`cos_payoff_end`, below 0 only for a strike above the
  range). Price per discounted strike: `l_j / W + e^h_j S_j - e^(h_j - l_j) Σ Re C_k` (`cos_put_sum`). The smile prices are
  those of its options, and `N` does not depend on the spread of the strikes, but for binaries with a
  tolerance, whose lower end follows the smallest strike (#174).
- The series (`cos_put`, one method per mode) has complex coefficients `C_k` shared by the strikes and, in
  `SerialMode`, sums them per strike with a Clenshaw recurrence (`clenshaw_exp_sums`, four strikes per loop, #118):
  one `sincos` per strike instead of one `cos` per term and strike, 5-9 times faster for smiles of 100-500 strikes, no
  gain on a single option, where the characteristic exponent dominates.
- Other modes (GPU, `cos_put_device`) cannot run the recurrence, sequential in `k` and indexing the coefficients element-wise.
  The term k = 0 is `cos_first_term` and the indices start at 1, so no kernel divides by `u_0 = 0` (`gpu.md`).
  A smile keeps the N×K broadcast `r cos(u l + p)` (`phased_cos`), modulus and phase of `C_k` in closed form
  (`cos_modulus`, `cos_phase`), one broadcast each, and `Σ Re C_k` stays on the device (`cos_total`, a vector of one element); one option
  is a single reduction (`cos_payoff_sum`). The whole smile (`cos_smile_put`) has one reverse rule, two passes over terms × strikes (D-031). On an MX150 a kernel costs 10-30 μs whatever it computes and a number read back as much again: the
  first version of #155, with separate broadcasts for `g_k`, its parts and the sum on the host, was 1.4-1.5 times slower than the
  shared range at the same terms. A smile through one broadcast with the payoff in it (a `sincos` and two `exp` a term) was
  2-4 times slower in Float64 and with 1001 strikes: there the cost of a term counts.
- The COS nodes are `cos_term_indices(N, mode) .* du`, integer indices times `π / (b - a)`, not a float range (Enzyme,
  `autodiff.md`); they follow the range, like the coefficients (#64, D-016). #96: Float32 Heston is
  2.2x slower than Float64 on the host.
