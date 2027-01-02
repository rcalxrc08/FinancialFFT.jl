# Documentation

The Documenter site (`DeployPage.yml`).

## Inputs

| Load | Why |
|:--|:--|
| `make.jl` | runs `figures.jl` first, then the pages (Guides, Explanation and Reference), then the redirects of the pages that are gone |
| `figures.jl` | the picture of the home page, the charts, and the `chernoff` figure, in light and dark SVG |
| `src/assets/measurements.toml` | the measured times of the gradients |
| `formulas.jl` | results derived with Symbolics from `characteristic_exponent_i`, each checked against the package before it is shown: `ψ(1)` (against FinancialMonteCarlo's `compute_drift`), the variance, skewness and kurtosis coefficients (TaylorSeries), the moment strip (`exponential_moment_bound`) and the table of Lee's wing slopes, with a check of the Carr-Madan damping caps (`carr_madan_damping`); `ψ` itself only as the column of the process table |
| `references/docs_design.md` | the reader, the job of each page, the rules of the text and of the look |
| `references/public_api.md` | every exported name is documented |
| `references/workflows.md` | how to build the docs |

## Process

- `smile_series.md` follows `src/03_utils/clenshaw_smile.jl` and D-019 to D-021 (lanes, the ForwardDiff method of the extension): keep it in
  plain words, no pullbacks, with references. Its "One range per strike" follows `cos.jl` (#155).
- `error_control.md` (Theory) has every bound of the tolerances with its proof, and says which ones are estimates: change it with `src/02_range/`,
  `fft_parameters.jl`, `cos.jl`, `control_variate.jl` and `plans.jl`. `methods.md` "Parameters from a tolerance" is its version in words. Its `@example` blocks check the
  Poisson copies of Lewis, the mirrored paths of COS, the suprema of the costs and the constants of the interpolation, and measure every method.
- `truncation_range.md` follows `src/02_range/extrema_computation_opt.jl`; the chart of `ad.md` draws
  `src/assets/measurements.toml`, from `benchmark/ad.jl`.
- The design files are identical copies across the rcalxrc08 packages: edit them together. A pull request that changes `docs/` builds the site and keeps it as the artifact `docs-preview` (`DeployPage.yml`); only `master` publishes.
- `make.jl` sets `canonical = "https://rcalxrc08.github.io/FinancialFFT.jl/"` in `Documenter.HTML`, so search engines index one copy of each page; change it with the deployment.
- GR excludes 0.73.28 and 0.73.29 in `Project.toml` (`"0.73 - 0.73.27, 0.73.30"`): once a process has drawn a few
  figures, those two releases draw new colours with GR's colormap (purple, grey) instead of the theme's
  ([sciapp/gr#210](https://github.com/sciapp/gr/issues/210)). 0.73.30 draws like 0.73.27 (checked 2026-12-13 on the
  seven docs builds against the sites built with 0.73.27: the same colours on every page, but for the shades of
  FinancialMonteCarlo's hero gradient, within 10/255). Both stop drawing new colours after about 900 distinct colours
  in one process; the figures the docs draw with GR stay well below.

## Outputs

A site that builds with no warnings.

## Verify (Kaimon)

| Check | Expect |
|:--|:--|
| Docs build in a separate process: `julia --project=docs docs/make.jl` | builds, no warnings |
