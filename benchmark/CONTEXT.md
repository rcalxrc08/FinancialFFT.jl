# Benchmarks

The suite that AirspeedVelocity.jl compares on every pull request (D-026), the AD tables of the docs, and the lane count of the Clenshaw sums.

## Inputs

| Load | Why |
|:--|:--|
| `benchmarks.jl` | `SUITE`: every model with COS and with a quadrature in `Float64` and `Float32`, every method on Black–Scholes, the gradients (ForwardDiff, Zygote, Mooncake, Enzyme on Heston) of every method and of every model, the other number types, nine smiles by `pricer` and on a plan, the densities, the Chernoff range |
| `ad.jl` | every back-end, every method, the Heston tasks, as multiples of a price (`docs/src/ad.md`) |
| `ad_gpu.jl` | ForwardDiff, Zygote, Mooncake (Enzyme with `FFT_AD_ENZYME=1`) in `CudaMode`, every method, Float32 and Float64, one process per row (needs CUDA in the environment) |
| `lanes.jl` | the Clenshaw lane count (#120): the losses at `julia --project=benchmark benchmark/lanes.jl <lanes>`; `.github/workflows/Lanes.yml` runs it on `ubuntu-latest` and `ubuntu-24.04-arm` (by hand, or on a pull request labelled `lanes`) |
| `Project.toml` | the environment of all; its `[compat]` follows the package's (FinancialMonteCarlo) |
| `references/performance.md` | where the numbers live, how to measure |

## Process

- **On a pull request** (`.github/workflows/Benchmark.yml`, the same file in every package of the author) AirspeedVelocity runs the suite of the branch
  on master and on the branch, one process each, and keeps one comment. The ratio is master over the branch: above one, the branch is faster. Against any other version, by hand:
  `gh workflow run Benchmark.yml --ref <branch> -f base=v0.11.7`, tables in the summary of the job.
- **A ratio beyond 20%** is measured again before it is believed: a version is one process on a shared runner, and processes differ by up to a third on
  the same code (#162). A wide ± is noise by itself (2.01 ± 2.7 on the same code, FinancialClosedForms.jl#13). Locally `ab_bench.py` of the kaimon-workflow tools runs the same suite, or a part of it, on
  two versions in alternating fresh processes.
- **A row has a reason** (D-041): it measures a path of the package that no other row measures, or a use in FinancialCalibrator. At most about 10 MB a call, or the garbage collector decides the time (#162). A new row
  replaces one that always moved with another: `bench_history.py` of the kaimon-workflow tools reads the comments of the past pull requests.
- On a breaking release keep the previous version in the package's own `[compat]` of `Project.toml` here: AirspeedVelocity installs both versions in it.
- The whole suite needs about 7 GB in one process (the code of the gradients is never freed): not on a small machine next to other work.
- A hot-loop change is timed before and after, old commit in a `git worktree`, fresh processes, idle machine.

## Outputs

The comment of the pull request; the tables of `docs/src/ad.md`.
