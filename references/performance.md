# Performance

_Where the measurements live and how to measure._ (Layer 3 reference; `benchmark/` updates them.)

| Numbers | Where |
|:--|:--|
| BenchmarkTools suite: Black Scholes per method, models, densities, the Chernoff range in Float64/ForwardDiff/TaylorN, `CosMethod(ε)` and its gradient tolerance, pricing plans against `pricer` | `benchmark/benchmarks.jl`; the comment of each pull request compares it with master (`Benchmark.yml`, AirspeedVelocity.jl, D-026) |
| AD: every back-end, every method, Heston tasks (gradient, Jacobian, gradient in the strikes, Hessian) as multiples of a price | `benchmark/ad.jl` → `docs/src/ad.md` "Choosing a back-end" |
| AD on the GPU (ForwardDiff, Zygote, Mooncake, Enzyme in `CudaMode`, Float32 and Float64) | `benchmark/ad_gpu.jl` (needs CUDA in the environment; one process per row) |
| Hermitian FFT density, FFT planning, ReverseDiff tape | `densities.md`, `fft_utils.md` |
| Chernoff range vs bisection | `range.md` |
| Carr-Madan weights, rationals in lazy complex arguments | `methods.md` |
| COS smile recurrence, Lewis | `methods.md` |
| Pricing plans against `pricer`, per method and model | `methods.md`, D-024 |

How to measure:

- A hot-loop change is timed before and after (old commit in a `git worktree`), in alternating fresh processes on an idle machine. A ratio beyond
  20% in the comment of a pull request is measured again so before it is believed (#162).
- Zygote: interpolated non-constant arguments, no `$(args)...` splat (FluxML/Zygote.jl#1752, fixed in Zygote 0.7.19:
  still the fair way to time it on older versions).
- #92 closed (a surface in one batch on the GPU, D-043), #106 closed (`CosDensityMethod` in closed form: about 1 MB per gradient of a smile, was 0.4-0.8 GB). On the GPU measure Float32 (the MX150 runs Float64 at 1/32; Float64 timings of `FFTDensityInverter` varied by up to 10x between runs), each case in a fresh process.
