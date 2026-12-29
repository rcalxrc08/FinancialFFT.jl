# Stage 04: characteristic exponents

_`src/04_charexp/charexp.jl`._ (Layer 3 reference; `docs/src/models.md` documents the exponents.)

- Per-process `characteristic_exponent_i(imv, process)` (scalar) and `characteristic_exponent_vi` (broadcast),
  implemented as real functions of an imaginary-argument input (`ψ(v) = ψ_i(v*im)`) to avoid complex arithmetic. A new
  process needs these methods (and `exponential_moment_bound` with semi-heavy tails, `range.md`).
- A broadcast of `characteristic_exponent_i` over a lazy argument (`v .* im .+ c`) goes to `characteristic_exponent_vi`
  through a `Base.broadcasted` overload, in a loop of its own: faster than fusing the scalar exponent into the
  surrounding broadcast (Lewis 0.68 against 0.95 ms, FFT density 1.60 against 1.93 ms on Merton without it), at the cost
  of one array; an array argument is broadcast element by element. Aqua excludes the ambiguity of this
  `Base.broadcasted` against `Dictionaries.DictionaryStyle` (`test/aqua_test.jl`).
- The vectorised Lévy exponents multiply by `T` inside their broadcast (`T = true` by default, exact): `.* T` after it
  made a second complex array per call (#111). Heston's is one broadcast of the `@inline` scalar kernel `heston_exponent`
  (also the scalar exponent; constants from `heston_constants`): as fast as its six step broadcasts and a sixth of the
  memory, forward modes and Mooncake 5-17% faster, Enzyme reverse 2-10% slower; Zygote differentiates it 10-13 times
  slower, so it has a ChainRules rule, on `heston_exponent_values` (the constants as arguments): the value and the closed-form partials in one
  broadcast (`heston_value_and_partials`), the six cotangents of the constants in one reduction (D-031). The partials are those of the plans (`heston_transient_partials`).
  Mooncake takes the same rule, ForwardDiff and Enzyme the same partials at each node (D-037).
- Its ChainRules `rrule` (Zygote) takes the value and the pullback of `characteristic_exponent_vi` from one
  `rrule_via_ad` in the forward pass (#77; recomputing it in the pullback cost 5-25% of a gradient, CPU and GPU, Float64
  and Float32).
- Methods call the three-argument `characteristic_exponent_i(imv, process, T)`, the log of `E[exp(imv X_T)]`, which
  is `ψ_i * T` for a `FinancialMonteCarlo.LevyProcess`: a process that is not Lévy (Heston, nonlinear in `T`) defines the three-argument `_i`/`_vi`
  instead.
- `exp(-γT)` (Heston) and the Merton jump term `exp(…) - 1` go through `exp_or_zero`: at large frequencies they
  underflow, and the subnormals made Heston's exponent 35% slower in Float32 (#96).
- Where `exp(-γT) < eps e⁻⁴` (`heston_decayed`) it is dropped: the exponent is then a line in `T`, `κθ/σ² ((β - γ) T - 2 log((γ + β) / 2γ)) + v0 α / (γ + β)`
  (`heston_limit`), whose log and ratio do not depend on `T` (D-028). `heston_grid_values` keeps those with `γ`, `β`, `v0 α` for a pricing plan;
  `maturity_exponent` runs the operations of `heston_exponent`, bit for bit (60000 random points, both float types), with a ChainRules rule from
  closed-form partials (`heston_partials`). The errors against BigFloat are those of the formula without the cut.
- Complex `sqrt` goes through `sqrt_mod` (Mooncake cannot differentiate Base's, `autodiff.md`).
- `LogNormalMixture` (#82): `log(Σ wⱼ exp(ηⱼ² T (u² - u) / 2))`, three-argument only. The component that decays slowest is taken out of the
  sum: the smallest variance on a contour (`Re(u² - u) < 0`), the largest at a real argument outside `[0, 1]`; the other terms go through
  `exp_or_zero`. The vectorised one writes a term per component, then their sum: on 2001 nodes and three components the value takes 293 against
  347 μs in one fused broadcast, Zygote 1.2 against 3.1 ms, ForwardDiff the same, Mooncake 1.07 against 0.73 ms.
  Its moments are all finite (`moment_bound_declared`).
- Open: `ShiftedProcess` by a strike shift (an issue of its own, #82 has the first notes), #90 (Heston from an arbitrary starting
  variance). `charexp_and_ders.jl` (untracked, git-excluded) is WIP for derivatives.
