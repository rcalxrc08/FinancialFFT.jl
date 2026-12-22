# Benchmarks

The BenchmarkTools suite (Benchmark workflow) and the AD tables of the docs.

## Inputs

| Load | Why |
|:--|:--|
| `benchmarks.jl` | the suite, built in parts: Black Scholes per method, models, densities, the Chernoff range in Float64/ForwardDiff/TaylorN, `CosMethod(ε)` chosen at every price, once, and with a gradient tolerance, nine smiles by `pricer` and on a plan |
| `run.jl` | one part per process: `julia benchmark/run.jl OUT.json [PACKAGE_DIR]` |
| `compare.jl` | `julia benchmark/compare.jl HEAD.json [BASE.json]` |
| `ad.jl` | every back-end, every method, the Heston tasks, as multiples of a price (`docs/src/ad.md`) |
| `lanes.jl` | the Clenshaw lane count (#120): the losses at `julia --project=benchmark benchmark/lanes.jl <lanes>`; `.github/workflows/Lanes.yml` runs it on `ubuntu-latest` and `ubuntu-24.04-arm` (by hand, or on a pull request labelled `lanes`) |
| `ad_gpu.jl` | ForwardDiff, Zygote, Mooncake (Enzyme with `FFT_AD_ENZYME=1`) in `CudaMode`, every method, Float32 and Float64, one process per row (needs CUDA in the environment) |
| `references/performance.md` | where the numbers live, how to measure |

## Process

- The benchmark `[compat]` follows the package's (FinancialMonteCarlo).
- A hot-loop change is timed before and after, old commit in a `git worktree`, fresh processes, idle machine.

## Outputs

Benchmark workflow summaries and artifacts; the tables of `docs/src/ad.md`.
