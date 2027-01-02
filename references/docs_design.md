# Documentation design

_The Documenter site: who reads it, what each page is for, how it looks._ (Layer 3 reference: stable facts, loaded only when a stage CONTEXT.md lists it.)

## The reader

A quant or a Julia programmer who prices European options in a model with jumps or with a volatility that moves. They want a price that they can trust, and do not have to know what a characteristic function is.

What the package does and similar ones do not, in the order the home page shows it, each with code and its result:

1. The reader gives an error, and the package chooses the rest, in every model.
2. It takes the same call as a simulation of FinancialMonteCarlo.
3. The Greeks have no noise, also those of a binary option.
4. The density of the return, in models where no formula exists.

## The pages

One job for each page ([Diataxis](https://diataxis.fr)): how-to guides, explanations, a reference. `make.jl` has their order.

| Page | The question it answers |
|:--|:--|
| `index.md` | What is it, and is it for me? |
| `methods.md` | Which method, and what does its tolerance mean? |
| `models.md` | Which model, and how do I add mine? |
| `payoffs.md` | How do I price many strikes or maturities? |
| `ad.md` | Which differentiation package, and when are the derivatives wrong? |
| `plans.md` | How do I price the same options many times? |
| `densities.md` | How do I get the density? |
| `gpu.md` | How do I use a GPU or another number type? |
| `exponents.md`, `error_control.md`, `truncation_range.md`, `smile_series.md`, `spectral.md` | Why is it right? All the mathematics, with its proofs |
| `api.md`, `references.md` | Reference |

- An address never disappears: `make.jl` leads the old `calibration/` to FinancialCalibrator.jl. FinancialMonteCarlo.jl links to `models/#Martingale-correction`, and VibratoMonteCarlo.jl and the personal website to `spectral/`: keep them.
- `spectral.md` links to VibratoMonteCarlo.jl's page `spectral/` by its anchors: keep them in step when either page changes.

## Rules for the content and the look

They are those of FinancialCalibrator.jl, in its `references/docs_design.md`: the answer first, plain English, no internal names nor issue numbers, a table only for a lookup with two or three columns, one picture on the home page. For this package:

- An example calls a method with a tolerance, `CosMethod(1e-6)`. A fixed size is for a reference, and in "Give the size yourself".
- Say "an error below 1e-6", and where it is an estimate. A limit that changes a result is in `methods.md` or in "When are the derivatives wrong?" of `ad.md`.
- A rule of the tolerances that changes in `src` changes in `error_control.md` too, with its row in "Proved and estimated". A bound without a proof is called an estimate.
- A list with a link to a heading of its own page must not have that link as code: `site.css` takes such a list for the index of a reference and sets it in columns.

## How it is built

- Derived formulas are never typed by hand: `docs/formulas.jl` generates them with Symbolics from `characteristic_exponent_i`, and checks each one numerically.
- `figures.jl` draws the picture of the home page (an SVG written by hand, from the variables of its `@example` block) and the charts, each in a light and a dark variant. Plots exports a `density` too: write `FinancialFFT.density` there.
- The measured times are in `src/assets/measurements.toml`, with the machine, the version and the date. They come from `benchmark/ad.jl`: run it on an idle machine, edit the file, and the chart follows.
- The `julia` blocks of `ad.md` and `gpu.md` are run by hand, because their packages are not in `docs/Project.toml`.
- `style.css`, `site.css`, `home.css`, `figures.css`, `theme.js` and `page.js` are identical in the docs of all the rcalxrc08 packages: edit them together.
- The logo is drawn by `etc/logo.jl`; `make.jl` copies it and the favicon from `etc/`.
- Local preview: `CI=true julia --project=docs docs/make.jl`, three minutes, then serve `docs/build` over HTTP. `DeployPage.yml` publishes the site from Actions.
