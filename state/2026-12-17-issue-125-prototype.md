# #125 prototype: dual-number reverse rules of the characteristic exponents (2026-12-17)

_Working note of the branch `claude/issue-125-prototype`. Goal: measure, not merge._

## Done

- `src/04_charexp/charexp.jl`: `model_parameters` (fields in order), `exponent_constants(M, fields...)`,
  `exponent_kernel(M)` for Heston (`heston_exponent`, unchanged) and VG (new `@muladd` kernel
  `variance_gamma_exponent`, which the vectorised VG exponent now broadcasts: VG prices may differ from `master` in the
  last bits); stubs `exponent_dual_forward`, `exponent_dual_pullback`, `exponent_node_cotangent`.
- `ext/FinancialFFTForwardDiffExt.jl`: the stubs (one broadcast of the kernel on `Dual{ExponentTag, FT, P + 2}`: one
  partial per field, one for T, one for the node), and the ChainRules `rrule` of `characteristic_exponent_vi` for
  `HestonProcess{FT...}` and `VarianceGammaProcess{FT...}` with IEEE floats; pullback `p̄_k = Σ real(conj(ȳ) ∂_k ψ)`,
  `v̄ = conj(ψ') ȳ`. The steps rule of `master` stays for other number types.
- `ext/FinancialFFTMooncakeExt.jl`: `rrule!!` primitive on `Vector` nodes, overlays materialising a lazy argument.
  Needs ForwardDiff loaded (the stubs live in its extension).
- Checks (`benchmark/issue125/check.jl`, Julia 1.12.7): exponent alone (Zygote, Mooncake) ≤ 7e-16 against ForwardDiff;
  the 9 × 12 losses (Heston/VG × Lewis/COS) Zygote, Mooncake, Enzyme reverse ≤ 7.4e-15. `hit.jl`: the rule runs once
  per gradient under Zygote and Mooncake.

## Measured (2026-12-17, Julia 1.12.7, 4-core cloud VM, `benchmark/issue125/bench.jl`)

Minimum of 4 fresh processes per version, alternating master / branch; raw lines in
`benchmark/issue125/bench_2026-12-17.log`. Ratio = branch / master.

| Loss (9 × 12) | Zygote | Mooncake | Enzyme reverse (control) |
|:--|:--|:--|:--|
| Heston Lewis | 14.57 → 12.93 ms (0.89), 33.8 → 15.8 MiB | 15.89 → 12.01 ms (0.76), 3.6 → 6.6 MiB | 8.70 → 10.48 (1.20, noise) |
| Heston Cos | 10.04 → 8.40 ms (0.84), 19.5 → 10.1 MiB | 9.29 → 7.54 ms (0.81), 2.2 → 3.8 MiB | 4.92 → 4.81 (0.98) |
| VG Lewis | 8.32 → 8.15 ms (0.98) | 5.67 → 6.56 ms (1.16) | 5.65 → 7.78 (1.38, noise) |
| VG Cos | 5.29 → 5.52 ms (1.04) | 4.14 → 4.28 ms (1.03) | 3.53 → 3.95 (1.12) |

Enzyme does not use either rule; its timings ranged 5.6-19.7 ms per process on the same case (VG Lewis). Worth it
for Heston (Zygote and Mooncake), not for VG.

## Open

- An `EnzymeRules` rule: Enzyme sees the lazy argument (`Broadcasted`) in the Lewis and COS pricers, so the rule must
  either materialise it (one array on every path) or push `v̄` through it.
- Lanes workflow (x64, Arm), GPU, nested duals (the rule only takes IEEE floats; other types keep the `master` paths).
