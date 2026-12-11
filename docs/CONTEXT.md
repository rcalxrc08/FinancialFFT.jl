# Documentation

The Documenter site (`DeployPage.yml`).

## Inputs

| Load | Why |
|:--|:--|
| `make.jl` | runs `figures.jl` first, then the pages (Guides and Reference) |
| `figures.jl` | figures in light and dark SVG, `calibration_data()`, `hero_figure`, the `chernoff` figure, the Float64 floor of the `convergence` figure (#40) |
| `formulas.jl` | results derived with Symbolics from `characteristic_exponent_i`, each checked against the package before it is shown: `ψ(1)` (against FinancialMonteCarlo's `compute_drift`), the variance, skewness and kurtosis coefficients (TaylorSeries), the moment strip (`exponential_moment_bound`) and the table of Lee's wing slopes and Carr-Madan damping caps (`carr_madan_damping`); `ψ` itself only as the column of the process table |
| `references/docs_design.md` | the shared design, the calibration example, what must stay in step with the code |
| `references/public_api.md` | every exported name is documented |
| `references/workflows.md` | how to build the docs |

## Process

- `calibration_data()` runs the page's own `@example calibration` blocks: keep the variable `model_vols` and the block
  structure.
- `methods.md` "Truncation range" follows `src/02_range/extrema_computation_opt.jl`; `ad.md` tables come from
  `benchmark/ad.jl` and `benchmark/ad_gpu.jl`.
- The design files are identical copies across the rcalxrc08 packages: edit them together.
- `make.jl` sets `canonical = "https://rcalxrc08.github.io/FinancialFFT.jl/"` in `Documenter.HTML`, so search engines index one copy of each page; change it with the deployment.
- GR is capped at 0.73.27 in `Project.toml`: from 0.73.28 (0.73.29 included), once a process has drawn a few
  figures, GR draws new colours with its colormap's (purple, grey) instead of the theme's
  ([sciapp/gr#210](https://github.com/sciapp/gr/issues/210), closed as fixed in 0.73.29, which still does it;
  checked 2026-12-11). Remove the cap when a GR release draws `docs/figures.jl` in the theme colours.

## Outputs

A site that builds with no warnings.

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| Docs build in a separate process: `julia --project=docs docs/make.jl` | builds, no warnings |
