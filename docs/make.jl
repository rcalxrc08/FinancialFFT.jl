using Documenter, FinancialFFT, FinancialMonteCarlo
# Documenter takes the logo and the favicon from the assets: etc/ holds the only copies, and git keeps no empty folder.
assets = mkpath(joinpath(@__DIR__, "src", "assets"))
for asset in ("logo.png", "favicon.ico")
    cp(joinpath(@__DIR__, "..", "etc", asset), joinpath(assets, asset), force = true)
end
# The figures are computed with the package, in a light and a dark variant (see figures.jl and assets/figures.css), in
# a module of their own: Plots exports a density, which would make the one of FinancialFFT ambiguous in Main.
module DocumentationFigures
include(joinpath(@__DIR__, "figures.jl"))
end
# The derived formulas are generated with Symbolics from the package (formulas.jl, called by the @eval blocks of the
# pages), in a module of their own too.
module DocumentationFormulas
include(joinpath(@__DIR__, "formulas.jl"))
end
makedocs(format = Documenter.HTML(prettyurls = get(ENV, "CI", nothing) == "true", canonical = "https://rcalxrc08.github.io/FinancialFFT.jl/", assets = ["assets/favicon.ico", "assets/figures.css", "assets/style.css", "assets/site.css", "assets/home.css", "assets/theme.js", "assets/page.js"], edit_link = "master"), repo = Remotes.GitHub("rcalxrc08", "FinancialFFT.jl"), sitename = "FinancialFFT.jl", modules = [FinancialFFT], pages = [
    "Home" => "index.md",
    "Guides" => [
        "Choose a method" => "methods.md",
        "Choose a model" => "models.md",
        "Price a smile or a surface" => "payoffs.md",
        "Choose a differentiation package" => "ad.md",
        "Price the same options many times" => "plans.md",
        "Get the density" => "densities.md",
        "Use a GPU, or other number types" => "gpu.md",
    ],
    "Explanation" => [
        "Characteristic exponents" => "exponents.md",
        "Error control" => "error_control.md",
        "Truncation range" => "truncation_range.md",
        "Series of a smile" => "smile_series.md",
        "The Dual Spectral Theorem" => "spectral.md",
    ],
    "Reference" => ["API" => "api.md", "References" => "references.md"],
])
# The pages that are gone: their addresses lead to the page that has the subject now.
for (old, new) in ("calibration" => "https://rcalxrc08.github.io/FinancialCalibrator.jl/calibration/",)
    page = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>This page moved</title><link rel="canonical" href="$new"><meta http-equiv="refresh" content="0; url=$new"><p>This page moved to <a href="$new">$new</a>.</p></html>"""
    write(joinpath(mkpath(joinpath(@__DIR__, "build", old)), "index.html"), page)
end
