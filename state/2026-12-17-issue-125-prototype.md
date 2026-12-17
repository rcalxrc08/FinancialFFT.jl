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

## In progress

- `benchmark/issue125/bench.jl`: master vs branch, fresh processes, 2 each alternating (first run started 16:30 UTC).
- Optional: an `EnzymeRules` rule (Enzyme reverse does not see the ChainRules/Mooncake rules: its column is a control).
- Then: table as a comment on #125 (no PR).
