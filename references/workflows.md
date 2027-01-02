# Workflows: commands, Kaimon, CI, releases

_How to run, test, benchmark, document and release._ (Layer 3 reference.)

## Kaimon session

- `start_session(project_path = "C:/Users/Nicola/.julia/dev/FinancialFFT")`; `kaimon.toml` pins Julia 1.13.
- First call: `ex(q = false, e = "(VERSION, Base.active_project(), pathof(FinancialFFT))")`.
- The AD back-ends are test dependencies: check them through `run_tests()` (or `Pkg.test(test_args = [...])` in a
  separate process, suites take minutes).
- Do not run `julia --project` scripts that precompile this package while the session is open (Revise keeps the old
  code); restart the session afterwards.

## Commands

```julia
] test FinancialFFT                      # full suite (what CI runs)
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. -e 'using Pkg; Pkg.test(test_args = ["extrema_computation", "multiple_options"])'  # selected suites
julia --project=. -e 'using Pkg; Pkg.test(test_args = ["gpu"])'  # GPU suite, needs a CUDA GPU (not in SUITES, not run by CI)
gh workflow run Benchmark.yml --ref <branch> -f base=v0.11.7     # the suite against any version (benchmark/CONTEXT.md)
julia --project=docs docs/make.jl
julia -e 'using JuliaFormatter; format(".")'   # .JuliaFormatter.toml (margin=1200)
```

## CI

`CI.yml`: Julia `1` (the latest release; the lowest supported is 1.11), ubuntu, four jobs in parallel, each with its suites (the lines of `suites`). `Benchmark.yml`: AirspeedVelocity.jl compares the
suite with master on every pull request, in one comment, and with any ref on demand, in the job summary (D-026).
 `DeployPage.yml` (docs), `TagBot.yml`, `CompatHelper.yml`. CI uses the
custom registry `rcalxrc08/LocalRegistry` for `PatternVectors`, a dependency registered only there (FinancialMonteCarlo
is in General); add it when setting up a fresh environment. Default branch `master`.

## Sub-environments

- The FinancialMonteCarlo compat is the same in the package, tests and docs (`"0.13"` since 0.11.8): change them together. `benchmark/` keeps the
  previous one too, for the version it compares with.
- `benchmark/` and `docs/` load the package through `[sources]` with a path; each has a `[compat]` entry for the package
  itself, so CompatHelper does not open PRs to add one. Bump these entries in the same commit as a breaking version bump,
  otherwise the environment fails to resolve.

## Release

Bump `version` (and the package's own compat in `docs/` and `benchmark/` on a breaking release), push to `master`, wait
for CI, then register the commit on the private registry `localregistry` (`rcalxrc08/LocalRegistry`, not General) with
`LocalRegistry.register` from Julia 1.13, where LocalRegistry.jl is installed (`julia +release`), and push the registry.
The private registry has no TagBot: tag `vX.Y.Z` on the registered commit and create the GitHub release by hand, on the
`GitHub` remote. Then widen the `FinancialFFT` compat of VibratoMonteCarlo and FinancialCalibrator (and of their
sub-environments). Of the author's packages only FinancialMonteCarlo and FinancialToolbox are in General. `NEWS.md` collects the release notes of the next version as changes land (breaking changes
first); the GitHub release copies its section.

## Working tree

Untracked scratch files are excluded locally (`.git/info/exclude`: `src/*/* copy*.jl`, `*_old.jl`, `zygote_mwe.jl`,
`charexp_and_ders.jl`, `pluto/`, …). Only files `include`d in `src/FinancialFFT.jl` are live code; do not edit the copies.
