# Status

_What is in flight. Layer 4: volatile, rewritten freely; GitHub issues are the source of truth for tasks, this file is
the index an agent reads first._ Updated: 2027-01-02

## Current focus

Unreleased, #92 (D-043): a surface on the GPU is one batch, every maturity in the same kernels, with COS, Lewis and the two Carr-Madan methods, and one reverse rule. Prices 14 to 70 times faster than one maturity after the other, gradients 7 to 64 times (MX150, `Float32`). The CPU keeps its loop.

Unreleased, #173 (D-042): `gradient_tolerance` computes how the range and the exponent move with each parameter, in place of guessing it: the derivatives of Kou with rare jumps down erred by up to 9.9 times the tolerance. The bound of #151 with computed slopes, for every model.

0.11.15 (2027-01-02, LocalRegistry), #220: with the forward mode of Enzyme a gradient of the Carr-Madan methods could be wrong when a garbage collection ran between the allocation and the `copyto!` of `gridding_padded`: Enzyme does not keep the tangent alive. The padding of the host is a loop, that of the device is in the CUDA extension. Do not write `copyto!(similar(...), c)` on the path of a derivative.

CI (2027-01-02, #81, #140): the tests run in four parallel jobs, the lines of `suites` in `.github/workflows/CI.yml`, with one report of the coverage; the benchmark suite has a row for each path (D-041), `Float32` and the gradients of every model included; five tests go through the public functions, and two functions that only tests used are gone.

0.11.14 (2027-01-02, LocalRegistry): #182, D-039. Whole suite on aarch64 and GPU suite (629 of 629, MX150) pass with the final code, 2027-01-01. One branch-free formula per model with its derivatives, for every back-end, on FinancialToolbox 0.8.17: the loops over a grid vectorize. Prices 1.1 to 4.6 times faster with a given size,
ForwardDiff gradients 1.04 to 3.2; a plan keeps nothing of Heston's exponent any more. The choice of a size evaluates 16 nodes at a time on the values of the model (#112): a smile with `CosMethod(1e-5)` 1.5 to 3.6 times faster, same sizes. Black–Scholes with Mooncake takes a third more memory than 0.11.13 and can be 8 to 13% slower (#216).
A model of the user needs one function, `characteristic_exponent_i` (#211, point 1), and Zygote differentiates one option in `Float32` with the Carr–Madan methods (#215). Then the documentation (#214) and the release.
#211, point 2, is answered: the separate loop of the exponent stays, prices are up to 5 times slower without it. Next: the rest of #211 (the explicit loops; `Float64`, Carr–Madan and the GPU to measure), FinancialFFT.jl#199 (`ShiftedProcess`), #92 (a surface in one launch on the GPU), #210.

0.11.13 (2026-12-29, LocalRegistry): #205 and #165 below, and the Enzyme rules with runtime activity (#203). GPU suite 629 of 629 (MX150, 2026-12-29).

#205 (2026-12-29, D-037): Mooncake, ForwardDiff and Enzyme take the partials of the Heston exponent from the function that Zygote's rule uses.

#165 (2026-12-28, D-036): the Carr-Madan methods sum at the strikes with a non-uniform FFT, exact to rounding, in place of the interpolation: the author keeps the two methods. The README starts with `CosMethod(1e-6)`.
Open: an FFT whose length is not a power of two, with a tolerance (up to twice fewer nodes).

0.11.12 (2026-12-28, LocalRegistry): the four changes below. GPU suite 629 of 629 (MX150, CUDA 6.6.0, HyperDualNumbers 5).

#167 (2026-12-28, D-035): one `Tolerance`, the sizing as the parameter of the supertype, `fixed_size` in place of `fft_grid` and the like; same numbers.

`ControlVariate` (2026-12-28, PR #202): the rates go to the closed form as they are (FinancialClosedForms 0.1.9), and `CarrMadanMethod(ε)` inside it takes hyper-dual numbers.

`LogNormalMixture` with every method (2026-12-28, PR #198, closes #82); `ShiftedProcess` has an issue of its own.

HyperDualNumbers 5 (2026-12-28), next to 4.2: it removes `hyper`, `eps1` and the other old names; the code has `Hyper`, `epsilon1`, `epsilon2` and `epsilon12`, which are in both.

Documentation design (2026-12-28, branch `docs-design`): the shared style changed, the calibration page dropped, the truncation range and the series of a smile on Theory pages of their own; rules in
`references/docs_design.md`.

0.11.11 (2026-12-28, LocalRegistry): #185, D-033 and the end of Julia 1.10 below. The GPU suite passes on Julia 1.13, 577 of 577.

Julia 1.10 dropped (the author's choice, 2026-12-27): the compat floor is 1.11, CI runs Julia 1.

#185 (D-032): plans that grow take a margin, so that a calibration does not start again for a rounding (a regression of #174 in FinancialCalibrator). Open: the plan keeps
the sizes of the extreme points that Nelder–Mead tries, and `ControlVariate(CarrMadanMethod(ε))` has no margin.

#189 (2026-12-27, D-034): the last `@ignore_derivatives` blocks are functions of `CONSTANTS`; same results, same times.

Float32 (D-033): NIG and Variance Gamma lost digits in the drift and in the exponential moment bound; the latter was a `DomainError`. Left: the noise of
`LewisMethod` in Float32 with a very small `κ`, and #177.

0.11.10 (2026-12-26, LocalRegistry): #160 below.

#160 (PR #181, D-031): one reverse rule for the exponent of Heston and one for the COS smile outside `SerialMode`: a Zygote gradient on the GPU launches 32 kernels in place
of 133 and takes a third of the time. Two faults of 0.11.9 fixed with it, both compile errors of Zygote on the GPU in Float32: `CarrMadanLewisMethod`, and the binaries of `LewisMethod`.
The GPU suite differentiated only Black–Scholes in Float64; it has now the Heston smiles in Float32, every method. Next: the same rule for the Lévy models (#182).

The mathematics of the tolerances is a page of the docs, `docs/src/error_control.md` (PR #180).

0.11.9 (2026-12-26, LocalRegistry): #174 (PR #175) and #99 (PR #176) below.

Fewer terms per price (2026-12-26, `state/2026-12-26-fewer-terms.md`): the control variate of #99 on the Lewis sum, with a step from Chernoff bounds of
the time value. Implemented as `ControlVariate(method)` (D-029): about a third of the terms of `CosMethod(ε)`, on any method, from `exponential_moment_bound`.
A one-off price is usually slower than with `CosMethod(ε)`, the gain is in the plans (`references/methods.md`). Next: FinancialCalibrator with it.

#151 investigated (2026-12-26, `state/2026-12-26-issue-151.md`): a closed-form bound of the differentiated series for the six models, at about
the terms of the estimate of #153, which missed its tolerance on Kou with `p` near 1. For Heston it holds with `κ + λ > 0` only. The package uses its structure with computed slopes (#173, D-042).

#174 (D-030): a shorter range for `CosMethod(ε)`, 15-35% fewer terms, one tail a side, which the plans of D-028 keep too. GPU suite with both: 549 of 549 (MX150, Julia 1.13).

0.11.8 (2026-12-26, LocalRegistry), on FinancialMonteCarlo 0.13 (its #147, #140): the types of the models have no number type, a Lévy model of a user is a
`<: LevyProcess`; only the compat and a test change for it. With it:

- plans for Heston (the part of its exponent without the maturity) and the COS range searched from the optima of the first price (PR #172, D-028, FinancialMonteCarlo.jl#94);
- #166 (PR #171, D-027): the constants for differentiation are one list, `src/01_hooks/constants.jl`, checked by the suite `constants`; the Mooncake gradients of
  `CarrMadanMethod(ε)` are 6-8x faster with it. Open: the same list in the other packages, and whether its loop becomes a macro in FinancialMonteCarlo.

GPU suite 480 of 480 (MX150). The rows that the benchmark comments of #171 and #172 had slower (Kou with `LewisMethod`, `CarrMadanLewisMethod` with ForwardDiff) are 0.94-1.03 of
0.11.7 in four alternated rounds on an idle machine.

0.11.7 (2026-12-25, LocalRegistry), FinancialMonteCarlo.jl#145 (PR #170): the Lévy models are the subtypes of `LevyProcess` of FinancialMonteCarlo 0.12.4, the list `linear_in_maturity` is
gone. Older versions of FinancialMonteCarlo have Heston under `LevyProcess`: never lower the compat below 0.12.4.

Benchmarks on AirspeedVelocity.jl (2026-12-24, D-026): a comment on every pull request compares the suite with master, the same workflow in every
package of the author.

0.11.6: #168 (PR #169), a regression of 0.11.5 in `Float32`. The range of the COS methods with dual numbers could be wrong or `NaN` where the slope of
D-025 is rounding; found by the benchmark of FinancialCalibrator (its #98). A scan of dual numbers against floats on random parameters finds such points, the tests on
usual parameters did not. GPU suite 480 of 480 (2026-12-24).

0.11.5 (2026-12-23, LocalRegistry): the second derivatives of `CosMethod` with few terms (PR #163, D-025, FinancialCalibrator.jl#88), NIG
under Mooncake over ForwardDiff. Tests 3666 of 3666 on Julia 1.10 and 1, the GPU suite 480 of 480. FinancialCalibrator 0.7.1 follows, with a warning
for a Hessian that is not that of a minimum.

0.11.4 (2026-12-23, LocalRegistry): the pricing plans (PR #158, D-024, FinancialMonteCarlo.jl#94), `init`, `solve`, `with_model`,
`with_market` and `widen!` specialised for the given grids and the tolerances. FinancialCalibrator 0.7 builds its loss on
them and drops its FinancialFFT extension; FinancialCalibrator 0.6.2, VibratoMonteCarlo and FinancialChebyshev pass with
0.11.4 on Julia 1.10 and 1. The GPU suite passes with the plans in `CudaMode`.

0.11.3 (2026-12-23, LocalRegistry): a regression of 0.11.2 on Julia 1.10, found by FinancialCalibrator's CI: `min` and `max` of dual
numbers in the COS payoff did not compile under Enzyme; now through `<` (`smaller`, `larger`), tested in `test/enzyme_test.jl`.
Before a release that touches a pricer, run FinancialCalibrator's suite.

0.11.2 (2026-12-23, LocalRegistry): #155 (PR #157), a COS range per strike of a smile (D-023), 3-66% fewer terms, faster at the same
terms on the CPU; Heston on DAX (FinancialCalibrator.jl#66) with QuantLib's 75 terms per option errs less than QuantLib. GPU suite 360
of 360, FinancialCalibrator 615 of 615 with its GPU tests. Zygote gradients of a smile on the GPU 0.99-1.19 of the
time: #160. Next: FinancialCalibrator's docs settings (proposal 5 of its #66).

0.11.1 (2026-12-22, LocalRegistry): `CosMethod(ε)` without the 1e-14 tail floor and `gradient_tolerance` (#148,
#141, D-022, PR #153), the terms of `CosMethod(ε)` and `LewisMethod(ε)` chosen 5-12x faster (PR #154), one Chernoff complex
step (#149, PR #150). FinancialCalibrator on DAX: the same optima, `CosMethod(1e-6)` 3.8x faster (FinancialCalibrator.jl#66).
Julia 1.10 is inferred, its workarounds removed, with PatternVectors 0.1.16 (#137, PR #156). Next: #140 (two dead
functions), #151 (a certified bound of the differentiated series: open as the record, D-042 uses its structure).

0.11.0 (2026-12-19, LocalRegistry): the complex `fft` support removed (#143, breaking; the downstream suites passed),
CosMethod(ε) range tail ε/(4P) (#139, 1.5-1.8x faster), `v_value_mod` through FinancialToolbox's `innermost_value`
(#145), the dead `density_array` per mode removed (#144), CI on Julia lts and 1 (#142; CosDensityMethod with Enzyme
broken on 1.10, #137). 0.10.10 (2026-12-18): #129 ForwardDiff smiles at plain θ (D-021), #131 HyperDualNumbers 4.1.
Open: #130, #137, #140 (test audit), #141.

0.10.8 (2026-12-17, LocalRegistry): the CPU Clenshaw sums several inputs per loop (#118, #120, #123) and fewer arrays
per price (#111); details under Active work and in `NEWS.md`.

0.10.6 (2026-12-13, LocalRegistry): #64 and `CosMethod(N; tail)` (PRs #115 and #116; D-016): the COS range keeps its
derivatives, `FinancialFFT.cos_fixed_method` for FinancialCalibrator.jl#55 (its PR #67 waits for this release). Checked
on the GPU (MX150) before the merge: the GPU suite as on `master` (312 passed; the 48 Zygote errors are
FinancialMonteCarlo.jl#114, fixed on its `master`, unreleased), FinancialCalibrator#67 593 passed with the GPU and the
SPX tests, VibratoMonteCarlo 568 passed with either version; the costs on the device are in D-016.

0.10.5 (2026-12-08): compat FinancialMonteCarlo 0.10, 0.11 (0.11.0: jump sizes by inversion, `subordinator_type`); the
full suite passes against 0.11.0.

Docs (2026-12-08, merged): `models.md` "Characteristic exponents" shows results derived with
Symbolics from `characteristic_exponent_i` (`docs/formulas.jl`): the martingale correction `ψ(1)` (checked against
FinancialMonteCarlo's `compute_drift`), skewness and kurtosis and their decay in `T` (TaylorSeries), the moment strip
(`exponential_moment_bound`) and Lee's wing slopes with the Carr-Madan damping caps; `ψ` is a column of the process
table. Docs compat FinancialMonteCarlo 0.10.4 (symbolic parameters need its `&` domain checks).

0.8.0 (2026-11-25, breaking, `NEWS.md`): FinancialMonteCarlo 0.10, the underlying is an argument,
`pricer(model, underlying, zero_rate, method, payoff)` and `density(model, underlying, zero_rate, method, T)`
(FinancialMonteCarlo#72); also #74, #78, #100 and Mooncake on the GPU (#63). VibratoMonteCarlo 0.7 and FinancialCalibrator
0.3 take it. 0.8.1: the local `[sources]` path committed in 0.8.0 removed (CI), README and docs converted. Open: #101
(Kou Chernoff range with rare up jumps). #102 done on `master` (2026-11-26): the calibration page's Levenberg–Marquardt
stops on the gradient and accepts a step within the rounding of the loss that halves the gradient. 0.9.0 (2026-11-26,
breaking, `NEWS.md`): `LewisMethod(ε)` (#48, Lewis part; `grid` field); VibratoMonteCarlo and FinancialCalibrator
widen their compat. COS from a tolerance next, together with #101. 0.10.0 (2026-11-26, breaking):
trapezoidal weights for the Carr-Madan methods (#104), `CosMethod(ε)` (#48, fixes #101). #48 closed 2026-12-08, the densities continue in #109. 0.10.1 (2026-11-27): `CosMethod(ε)` under ForwardDiff below the tail floor (found by FinancialCalibrator#10). 0.10.2 (2026-11-30): Carr-Madan methods on a complex-to-real FFT of length 2N, strike step π / A (#43, D-011). 0.10.3: Lewis `dot`. 0.10.4 (2026-12-01): Float32 without subnormals (#96, PR #105, D-012; up to 21x on the CPU, neutral on CUDA).

0.7.0 released 2026-11-22 (localregistry, tag `v0.7.0`; #95, #72, #89, #93, #51, #40; breaking #89, #93, `NEWS.md`);
VibratoMonteCarlo and FinancialCalibrator take it. On `master` since, for the next release (`NEWS.md`, Unreleased): #74,
#78, #100, Mooncake on the GPU (#63).

## Active work

None on a branch: `master` is released (0.10.8, 2026-12-17): Clenshaw sums of CPU smiles four strikes per loop (#118,
D-017), fewer arrays per price (#111 item 2, D-018), 4 lanes on every CPU (#120, D-019), CosDensity at many points eight
at a time, the rest four at a time (#123, D-020). GPU suite 360/360 (MX150) on the merged head. Lane counts are
measured on the runners with `.github/workflows/Lanes.yml` (label `lanes` on a PR).

## Known issues

| Issue | Symptom | Workaround |
|:--|:--|:--|
| #109 (density part of #88, closed) | density pricers stop at 1e-9 to 1e-10 with the default `M` (Simpson); the Carr-Madan floor was lowered 40-60 times in 0.10.2 (#43) | a larger `M` |
| #99 | Lewis, COS and the other methods sit on a Float64 floor of about `eps(S0)` (the subtraction from `S0 e^{-dT}`) | the convergence figure draws it (#40); control variate open |
| #81 | test suite 30-38 minutes on CI (~50 locally) | select suites with `test_args` |

## Enhancements and technical debt

- #98 closed (af1a35a, D-013): Zygote 2-5% faster; the blocks kept then are gone since #189.
- Enzyme against ForwardDiff (86e5300, D-014): forward wins on smiles and in FinancialCalibrator; reverse improved, still slower below ~5 parameters (next: the Heston exponent broadcast, the Clenshaw tape).
- #63 closed (30fbc42): Mooncake differentiates every method on the GPU.
- #91 barriers for Lévy models; #90 Heston from an arbitrary starting variance; `ShiftedProcess`
  by a strike shift (left out of #82).
- #64 differentiate the COS range (released in 0.10.6, PR #115, D-016; prompted by FinancialCalibrator.jl#66, Heston with `CosMethod(128)`); #109 the density methods from a tolerance; #110 (point 1 of #38, `value_model`).
- #42 closed (2026-12-04): step 1 kept (aa1b319); the complex Clenshaw array (steps 2-4) measured on every back-end and dropped: Enzyme forward 40-70% slower on Lewis smiles, though 33% faster on COS (numbers in the issue).
- #49 closed: `docs/src/spectral.md` and suite `spectral` (2026-12-03).
- #106 closed (2026-12-05): `CosDensityMethod` prices with the Simpson sums in closed form (geometric series, constants for AD): GPU Float32 smile gradient ForwardDiff 52 → 1.3 ms, Mooncake 5.3 s → 6.2 ms, 438 → 1 MB; CPU every back-end 3-2000x faster. Fixed on the way: Mooncake range activity (1e-8 → 1e-15) and the Zygote single-option S0 derivative of the prototype.
- #108 closed (2026-12-05): the COS range through `ignore_derivatives_mod` (Mooncake gradients 2e-8 → 1e-12).
- #107 closed (2026-12-05): `rrule` of `phased_cos_sum` (Zygote, Mooncake via `@from_rrule`): Lewis smile gradient on the GPU Mooncake 5.7 → 4.8 ms, Zygote 6.1 → 5.9 ms, COS Mooncake 5.5 → 5.2 ms, rest unchanged within noise.
- GPU AD study (2026-12-04, `benchmark/ad_gpu.jl`, docs `ad.md`): Float32, ForwardDiff best on every method (`CosDensityMethod` since #106); Enzyme fails on every method (Enzyme.jl#4094).

## Working notes

Notes of an active initiative live next to this file as `state/YYYY-MM-DD-<topic>.md`. When the initiative ends, move
what stays true into `references/` or `references/decisions.md` and delete the note.
