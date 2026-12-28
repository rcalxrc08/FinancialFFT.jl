# Documentation design

_The site, its figures and the shared design._ (Layer 3 reference.)

- `docs/make.jl` (Documenter) first runs `docs/figures.jl`, which computes the figures with the package and saves each
  as SVG in a light and a dark variant in `docs/src/assets/figures/` (git-ignored); `assets/figures.css` shows the one
  of the reader's theme. Figure palette (`THEMES`): blue, teal, amber, cyan, green, darker steps in the light theme.
- `references.md` lists the papers cited by the pages. `truncation_range.md` (Theory) explains the Chernoff range: the bound, the moment bound, the tolerance, the search; figure
  `chernoff`, the bound `t(s)` of the lower tail per model with the optimum of `chernoff_optimum`. Keep it in step with `src/02_range/extrema_computation_opt.jl`. `smile_series.md` (Theory) has the
  recurrences and the range per strike. `models.md` documents the characteristic exponents. Plots exports a `density` too: qualify it as `FinancialFFT.density` there.
- The guides say what to do and the theory says why, with the derivations: `methods.md` starts from a table of what one prices and the method for it, and links the theory. A calibration is the subject of
  FinancialCalibrator.jl: the page that did one by hand was dropped (2026-12-28), its address leads there (`make.jl`).
- The design is shared by the docs of all the rcalxrc08 packages (identical copies, edit them together): `assets/style.css` (Dark Quant palette), `theme.js` (the theme of the system, unless the reader picks one), `figures.css`,
  `site.css`, `home.css` (the landing page: hero, stat tiles, quick start steps, feature cards, flow diagram, results behind radio-button tabs) and `page.js`, which lists the sections of a page on the right of a wide
  screen. Its rules (2026-12-28):
    - text at about 75 characters a line (`--fc-measure`), code, tables, figures and formulas across the column (`--fc-column`): lines of code up to about 90 characters, or they scroll;
    - one colour for links, underlined in the text; inline code without colour; no numbers, chips or strips of links by hand;
    - table headers as they are written, never in capitals (ε, σ); a table first where the reader chooses;
    - statements as `!!! theorem "…"` or `!!! definition "…"`, a long proof as `!!! details "Proof"`;
    - the home page: what it is, how to start, the mathematics in short, then the rest. Every package keeps its Theory pages.
- The hero is `hero_figure` at the end of `figures.jl`: the densities of the six showcase models by
  `FFTDensityInverter`, as ridges (no volatility surface: that is FinancialCalibrator's hero). The sidebar groups the
  pages into Guides, Theory and Reference. `index.md` is the landing page; its GPU section is the target of `[GPU](@ref)` in
  `ad.md` and `methods.md`.
- `ad.md`, "Choosing a back-end": the tables printed by `benchmark/ad.jl` and `benchmark/ad_gpu.jl` (#61).
- Markdown tables need `|:--|` columns.
- `spectral.md` (Theory, #49): the Dual Spectral Theorem, `Taylor1` through `LewisMethod`; its `@example spectral` blocks check the identities of `d`, `r`, `S0` at build time (the same as `test/spectral_test.jl`) and link the VibratoMonteCarlo.jl page `spectral/` by its anchors (`#dual-spectral-theorem`, `#The-general-dual-theorem`, ...): keep them in step when either page changes.
- `error_control.md` (Theory): the mathematics of the tolerances, for a reader who wants the bounds and the proofs: notation and error budget, the Chernoff ends, the tail
  of a frequency integral, then one section a method, the plans, the rounding, a table of what is proved and what is estimated, and the measured errors. A rule that changes in
  `src` changes there too, with its row in that table; a bound without a proof is called an estimate.
- The logo and favicon live in `etc/` (drawn by `etc/logo.jl`).
- Derived formulas are generated with Symbolics at build time (`docs/formulas.jl`, a module `DocumentationFormulas` of
  its own in `make.jl`, called by `@eval` blocks), from the package's own functions, and each is checked numerically
  against the package before it is shown (as in VibratoMonteCarlo.jl): no derived formula is typed by hand.
