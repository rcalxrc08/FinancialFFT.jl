# Stage 02: the Chernoff truncation range

_`src/02_range/extrema_computation_opt.jl`: the range `[a, b]` of COS and of the densities, `chernoff_optimum`,
`brent_root`, `exponential_moment_bound`._ (Layer 3 reference; `docs/src/methods.md`, section "Truncation range", its figure
`chernoff` and `docs/src/error_control.md`, section "Tails of the log-return", must stay in step with this file.)

- `[a, b]` comes from a Chernoff bound on the tails of the log-price, `t(s) = (T ψ_i(mul s) - log ε) / s` minimised over
  `s` (#38): `t'(s)` has the sign of `g(s) - L`, `g = s κ' - κ` (increasing for a convex exponent `κ`), `L = -log ε`,
  and one complex step of `κ` gives `g` (real part `κ`, imaginary part over `h` `κ'`; `chernoff_g`); `mul = 1` is the
  upper tail, so the endpoint is `driftT + mul t`, and only skewed models tell the two sides apart.
- The complex step is `sqrt(eps(s))` for every model. With Heston, when `γ` is imaginary, rounding in the cancelling
  imaginary parts of `exp(-γT)` and the logarithm is divided by the step along with `κ′`. Reproduced at
  `HestonProcess(0.3, 0.2, 0, 1.5, -0.7, 0.04)`, `T = 0.001`, lower tail: `eps(s)` gives `κ′ = 0.06974` against a
  BigFloat reference `0.12159`, while `sqrt(eps(s))` yields the endpoint `-0.05004837` (the `eps` result is
  `-0.06614891`). The larger step changes no meaningful Chernoff objective for the other supported models in the tested
  cases. At the removable `γ = 0` point (`s = 1`, `κ + λ = ρσ`), the search evaluates `s = 1` when its admissible upper
  bound is sufficiently above 2; `sqrt(eps(s))` remains finite and accurate there without a special case.
- The bracket starts at `s_min = 1` and at the Gaussian guess `s sqrt(L / g(s))` from it (exact for Black Scholes,
  `~1/√T`, beyond the root for heavier tails), moved to the next guess, at least doubled, while `g < L`, and halved
  towards the lower end where the exponent overflows (`g` not finite).
- Then Brent's method (`brent_root`) in the coordinates `u = log(s / (B - s))` (`log s` for `B = ∞`;
  `BoundedCoordinate`/`UnboundedCoordinate`, chosen once by dispatch) and `log(g - g0)` (computed as one log of
  `(g - g0) / (L - g0)`: 1-8% faster ranges, and accurate to eps near the root, where a difference of logs cancels),
  where `g` is a line both for a Gaussian and near a pole of the exponent at the bound `B` (on `g` itself Brent ended in
  bisection: `g ~ exp(s²)` in Merton, the NIG root 4e-6 below `B`), to a relative tolerance `sqrt(eps(FT))` on `s`: `t`
  is flat at its minimum, so the endpoints match a solve to 1e-14 to about 1e-13, and any `s` gives a valid, wider,
  bound. 4-26 evaluations of the exponent per range (both tails), against 102-115 for the bisection it replaced (range
  3-18 times faster). VibratoMonteCarlo#57 plans to reuse `brent_root` for its American bisection.
- The Heston `exponential_moment_bound` solves `T / τ(s) - 1 = 0` for the explosion time `τ` with the same
  `brent_root`, written with the rate `heston_explosion_rate` = `1 / τ` (zero where the moments never explode,
  continuous through `D = 0`: no `Inf`, and type stable in Float32, where returning `Inf` made it a `Union`; the inverse
  has no closed form) (0.7 µs against 4.3 µs for the bisection), stepping back to the finite side. Everything in the float
  type of the model and the maturity, the tolerance too (`scaled_tolerance`, #159): `1e-12` in Float64, 5e-4 in Float32.
- From an optimum kept by a pricing plan (`KeptOptimum`, D-028) the search is a Newton step with the kept slope, then secant steps on
  `log(g / L)` in the same coordinate (`secant_root`): 2-4 evaluations per tail instead of 7, and the search above where they do
  not converge or end below its lower end `s_min`, where that search stops too. On 8000 random moves of the parameters per model and float type the ends of the range
  are those of the full search within 3e-12 in Float64, and in Float32 as close to the Float64 ones as those of the full search. At the parameters of the kept optimum they are the same bits.
- The search never evaluates beyond `B (1 - sqrt(eps))`, with `B = exponential_moment_bound(process, mul[, T])`, where
  `E[exp(mul s X)]` stops being finite (Kou `λ₊`/`λ₋`, VG/NIG from the log/sqrt argument, Heston from the moment
  explosion time, hence the `T`; `Inf` otherwise): past it `characteristic_exponent_i` returns meaningless finite
  values. A new process with semi-heavy tails needs an `exponential_moment_bound` method, accurate to `sqrt(eps)` in Float32 too: that of VG and NIG is the
  root of a quadratic, in the form without a difference of close numbers (`quadratic_moment_bound`, D-033).
- Tolerances: `scaled_tolerance(FT, 1e-14)`, `sqrt(eps(FT))` on the optimal `s` (also for the aliasing bound of
  `fft_parameters.jl`).
- The range is for `log(S_T / S0)`: on `y = log(S_T / K)` it moves by `log(S0 / K)`, with the same width, so `CosMethod`
  gives every strike of a smile its own range (#155, D-023); it moves with S0 and with K, derivatives included.
- Derivatives: `chernoff_optima` returns the optima `s*` as constants (`chernoff_optimum_constant`), `chernoff_range` the
  ends `driftT ± t(s*)` in the number type of the model. `CosMethod` keeps their derivatives (#64, D-016: exact, since
  `t'(s*) = 0`); the densities strip them (`ignore_derivatives_mod`).
  For second derivatives the optimum moves with the parameters to first order (`bound_at_optimum`, D-025).
- The search (`chernoff_optimum`) takes the exponent as a callable (`TailExponent(model, T, mul)` here) with
  `complex_step` and `exponential_moment_bound` methods, so other bounds reuse it (`AliasingExponent` of
  `fft_parameters.jl`).
- Still open from #38, now #110 (point 1, design to be approved): the search runs in the number type of the model (duals,
  TaylorN), whose derivative components are discarded; the proposal is one generic `value_model` rebuilding a process
  from the `v_value_mod` of its fields with `ConstructionBase.constructorof`, not a helper per model. #64 (done,
  D-016): the range of COS differentiated.
- The `oftype` in this file is on a constant path (FluxML/Zygote.jl#1751 does not bite).
