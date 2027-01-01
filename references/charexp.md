# Stage 04: characteristic exponents

_`src/04_charexp/charexp.jl`._ (Layer 3 reference; `docs/src/models.md` documents the exponents.)

- Per-process `characteristic_exponent_i(imv, process)` (scalar) and `characteristic_exponent_vi` (broadcast),
  implemented as real functions of an imaginary-argument input (`ψ(v) = ψ_i(v*im)`) to avoid complex arithmetic. A new
  process needs the first only (and `exponential_moment_bound` with semi-heavy tails, `range.md`): without a `characteristic_exponent_vi` of its own, a grid calls it for each node (#211).
- A broadcast of `characteristic_exponent_i` over a lazy argument (`v .* im .+ c`) goes to `characteristic_exponent_vi`
  through a `Base.broadcasted` overload, in a loop of its own: faster than fusing the scalar exponent into the
  surrounding broadcast (Lewis 0.68 against 0.95 ms, FFT density 1.60 against 1.93 ms on Merton without it), at the cost
  of one array; an array argument is broadcast element by element. Aqua excludes the ambiguity of this
  `Base.broadcasted` against `Dictionaries.DictionaryStyle` (`test/aqua_test.jl`).
- **One formula per model** (D-039, #182): `exponent_constants(model)` are its numbers, `exponent_formula(model)` the function `f(imv, constants..., T)` with the
  functions of Base, `value_and_partials(f, imv, constants..., T)` the value and its derivatives in every argument, without branches, with the functions of
  `BranchFreeMath` (FinancialToolbox). One argument goes through `exponent_at` (`f` itself: for one number Base is faster), an element of a grid through
  `exponent_lane`, a grid through `exponent_values`. Errors against BigFloat within 4e-15 for the formulas of the six models and their derivatives, a few times more for the small derivatives of the mixture.
- **The loop over a grid vectorizes** only if all of it is branch-free and inlined. `numbers...` stopped it: Julia compiles a function that only passes on its
  `numbers...` once for all types, four times slower. Write `numbers::Vararg{Any, N}) where {N}`.
- **Every back-end takes the derivatives of `value_and_partials`**: ChainRules rules of `exponent_at` and `exponent_values` (Mooncake takes the second), a method of `exponent_of_type`
  for the dual numbers of ForwardDiff, Enzyme rules of `exponent_at` and `exponent_lane`. The exponent is holomorphic in each argument: a tangent is the sum of `∂` times the
  tangents, a cotangent is `conj(∂)` times that of the result. ReverseDiff and the series differentiate `f`.
- Its ChainRules `rrule` (Zygote) takes the value and the pullback of `characteristic_exponent_vi` from one
  `rrule_via_ad` in the forward pass (#77; recomputing it in the pullback cost 5-25% of a gradient, CPU and GPU, Float64
  and Float32).
- Methods call the three-argument `characteristic_exponent_i(imv, process, T)`, the log of `E[exp(imv X_T)]`, which
  is `ψ_i * T` for a `FinancialMonteCarlo.LevyProcess`: a process that is not Lévy (Heston, nonlinear in `T`) defines the three-argument `_i`
  instead.
- `exp(-γT)` (Heston) and the Merton jump term `exp(…) - 1` go through `exp_or_zero`: at large frequencies they
  underflow, and the subnormals made Heston's exponent 35% slower in Float32 (#96).
- Where `exp(-γT) < eps e⁻⁴` (`heston_decayed`) the formula for one argument does not compute it: the search of the number of terms is mostly there, and
  `CosMethod(1e-5)` was 4% slower without. The loop over a grid always computes it: a branch would stop the vectorization.
- Complex `sqrt` goes through `sqrt_mod` (Mooncake cannot differentiate Base's, `autodiff.md`).
- `LogNormalMixture` (#82): `log(Σ wⱼ exp(ηⱼ² T (u² - u) / 2))`, three-argument only. The component that decays slowest is taken out of the
  sum: the smallest variance on a contour (`Re(u² - u) < 0`), the largest at a real argument outside `[0, 1]`; the other terms go through
  `exp_or_zero`. It is one of the formulas above, `mixture_exponent`, whose constants are the weights and the variances, as many as the components.
  Its moments are all finite (`moment_bound_declared`).
- Open: `ShiftedProcess` by a strike shift (an issue of its own, #82 has the first notes), #90 (Heston from an arbitrary starting
  variance). `charexp_and_ders.jl` (untracked, git-excluded) is WIP for derivatives.
