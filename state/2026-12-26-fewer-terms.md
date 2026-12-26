# Fewer terms per price, without bounds per model

_Study, no pricing code changed. Prototype: `state/2026-12-26-fewer-terms.jl`. FinancialFFT 0.11.7, QuantLib 1.44.1 (Python), Julia 1.13._

## Where we differ from QuantLibAAD

Its prices are those of `COSHestonEngine(model, 12, 75)`: the range `c1 ± 12 √c2`, 75 terms, no error control. On DAX (104 options, Heston at the
optimum of FinancialCalibrator.jl#66) it errs by 8.3e-3 index points, and by 2.7e-3 with 150 terms: its range is then the limit.

COS needs `N = u* W / π` terms: `u*` where `φ` has decayed, `W` the width of the range. Neither side has a better `u*`. For an error of 1e-2, by
maturity from 0.04 to 1.9 years: the QuantLib range needs 57, 71, 73, 64, 59, 56, 52, 48 terms, `CosMethod(1e-2)` takes 59, 93, 101, 88, 74, 64, 52, 44.
We take more in the middle because the range is conservative: `CosMethod(ε)` charges the whole mass outside it at the full strike. With the best
tail in hindsight the same COS needs 0.13 to 0.85 of the terms. Two things are lost in that budget:

- above `b` the put is zero and so is its even extension, up to `2b`: the right tail costs nothing until there;
- just below `a` the put and its extension differ by `e^(2a - y) - e^y`, zero at `a`, not by 1.

## The proposal: Lewis with a control variate

`C = C_BS(v) - F e^(k/2) / π ∫₀^∞ Re[e^(-iuk) (Φ(1/2 + iu) - Φ_BS(1/2 + iu))] / (u² + 1/4) du`, `k = log(K / F)`, the formula of #99.
`Φ(z) = E (S_T / F)^z`, `v = -8 log Φ(1/2)`, so that the integrand vanishes at 0; the result does not depend on `v`.

- **Step.** The trapezoidal rule of step `h = 2π / L` adds copies of the transformed function at the multiples of `L`. Without the control variate that
  function decays like `e^(-|k|/2)` whatever the model, so `L ≈ 2 log(1 / ε)`. With it, it is the difference of two time values, which
  decays like the tails: `L` is about the length of one tail for an option at the money, where COS has frequencies `π / W` with both tails in `W`.
- **Bound of the copies**, no model: `c(k) <= E[e^(sX)] e^(-(s-1)k) (1/s) ((s-1)/s)^(s-1)` for `s > 1`, and for the put
  `p(k) <= E[e^(-sX)] e^((1+s)k) (1/(1+s)) (s/(1+s))^s` for `s > 0`, minimised over `s`; the same for Black Scholes.
- **Cutoff**: the sum of the moduli on the nodes, an estimate as that of `truncation_frequency_bound`.

What a model provides: `ψ` alone. The end of its moment strip can be declared (`exponential_moment_bound`, as for COS) or found (next section).

## The moment strip from `ψ` alone

`M(s) = E e^(sX)` is `e^ψ(s)` while it is finite; beyond, the formula goes on with finite numbers that are no moments. `M` is the transform of a positive measure, so
its first singularity is on the real axis, at the end of the strip. Discs centred on the real axis march outwards from `[0, 1]`, where `M` is finite:
if `M` is analytic in the disc, its mean on the circle is its value at the centre and its first coefficient of negative order is zero (32 points, to 1e-9).
A disc that fails is shrunk, to 1% of its centre; then the march stops (`strip_end` in the prototype).

9000 random models (nine families, both sides): never beyond the true end; the median is 0.94 to 0.99 of it. The grids chosen with it have the terms of the declared
strip, 1.08 times at most. A test of values on a grid of the real axis (finite, convex, `|M(s + iu)| <= M(s)`) went beyond the end in 294 of them, Heston
and Kou with `p` near 1. It is a numerical test, not a proof: a singularity weaker than 1e-9 on the circle is missed. It costs about 1000 evaluations of `ψ` a side,
which stopping at the optimum of the Chernoff bound should reduce (not tried).

## Measurements

DAX, largest error of the 104 options, the same number of terms at every maturity:

| terms | QuantLib's rule | COS, tail 1e-5 | COS, best tail | new, automatic step |
|--:|--:|--:|--:|--:|
| 16 | 1.8e1 | 1.6e1 | 1.1 | 5.6e-2 |
| 24 | 3.7 | 3.5 | 2.6e-1 | 1.0e-2 |
| 32 | 1.1 | 9.3e-1 | 7.8e-2 | 2.1e-3 |
| 48 | 1.4e-1 | 9.6e-2 | 1.4e-2 | 1.2e-4 |
| 75 | 8.3e-3 | 3.9e-3 | 1.1e-3 | 3.9e-6 |

Terms at 1e-6, strikes 70 to 130, `CosMethod(1e-6)` | new, automatic: Heston T = 1 81 | 27; Heston DAX T = 1 125 | 37; Kou T = 0.1 52 | 16; Kou heavy T = 0.1
365 | 90; Merton T = 1 21 | 7; Variance Gamma T = 0.1 37 | 13; NIG heavy T = 0.1 465 | 121. Black Scholes takes one term, it is its own control variate.

Automatic choice on random parameters (nine families, 500 each, T 0.02 to 5, ε 1e-7 to 1e-2, three strikes): errors at most 0.51 ε, no case above ε;
the terms over those of `CosMethod(ε)`: median 0.28 to 0.38 (Black Scholes 0.06), at most 1.5.

Time, 13 strikes, Heston DAX, T = 0.7, fixed grids: COS 13.3, 20.0, 29.6 μs at 1e-2, 1e-4, 1e-6; the Lewis kernel of the package at the new terms plus the
control variate, timed apart, 3.7, 6.2, 8.7 μs. The choice of the grid was not timed.

Relative first derivatives (ForwardDiff, `h`, `n`, `v` constant): errors 0.7 to 16 ε, against 0.5 to 9 ε for `CosMethod(ε)`: they need the same care.

## What did not work, what is left

- **A stretched grid** `u = c sinh y`, best `c` and step in hindsight: 1 to 2.7 times fewer terms again for slow decays (Heston DAX at 1e-6 46 → 25 at T = 0.1,
  29 → 12 at T = 1), nothing for Heston at T = 0.1. No rule for `c`, no Clenshaw sum on it, and it failed on Variance Gamma heavy at T = 0.1 with a smile.
- **Variance Gamma heavy at T = 0.1** still needs thousands of terms at 1e-4: `φ` decays like `u^(-2/3)`, no step helps.
- Not studied: binaries, the GPU, the other AD back-ends, Float32, the time of the choice.
