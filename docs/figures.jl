# Figures of the documentation, computed with the package at build time and saved as SVG in src/assets/figures, in a
# light and a dark variant: the stylesheet assets/figures.css shows the one of the theme of the reader.
using FinancialFFT, FinancialMonteCarlo, FinancialToolbox, ForwardDiff, Plots, Printf, TOML
# GR draws without a display on the CI runner
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
gr()

const FIGURES = mkpath(joinpath(@__DIR__, "src", "assets", "figures"))

# The palette of the figures, in the order of its use: blue, teal, amber; `quiet` for the marks that are context. The diverging
# pair is blue below zero and amber above. The light variants are darker steps of the same hues.
const THEMES = (light = (series = ["#2563d9", "#0a8a6f", "#b86e0b", "#0b7fb3", "#2f8a3c", "#c2456e"], quiet = "#a7adb8", ring = "#ffffff", text = "#1f2328", muted = "#5b6470", axis = "#b9b4ab", grid = "#e6e3de", floor = "#f3f1ec", mesh = ["#dfe5f0", "#8fa9d6"], diverging = ["#2563d9", "#f1efeb", "#c47a12"], ramp = ["#9db8ec", "#2563d9", "#12306b"]), dark = (series = ["#4f8cff", "#00d4aa", "#ffb84d", "#38cfff", "#7ee787", "#ff6b9d"], quiet = "#5a6684", ring = "#0b1020", text = "#f5f7fa", muted = "#a0aec0", axis = "#3a4466", grid = "#252d47", floor = "#151b2e", mesh = ["#1b2442", "#3d5596"], diverging = ["#4f8cff", "#1d2540", "#ffb84d"], ramp = ["#c3d6ff", "#4f8cff", "#2b4a8c"]))
# The second encoding of the series, for a reader who does not see the colours
const MARKERS = [:circle, :rect, :utriangle, :diamond, :dtriangle, :star5]

# 760 points wide, the column of the text: on a phone a figure scrolls inside its frame instead of getting too small to read (site.css)
function base_plot(theme; kwargs...)
    return plot(; size = (760, 430), background_color = :transparent, foreground_color_text = theme.muted, foreground_color_guide = theme.muted, foreground_color_axis = theme.axis, foreground_color_border = theme.axis, foreground_color_legend = nothing, legend_background_color = :transparent, legendfontcolor = theme.text, titlefontcolor = theme.text, gridcolor = theme.grid, gridalpha = 1, gridlinewidth = 1, framestyle = :axes, fontfamily = "sans-serif", titlefontsize = 11, guidefontsize = 10, tickfontsize = 9, legendfontsize = 10, titlelocation = :left, left_margin = 3Plots.mm, bottom_margin = 3Plots.mm, kwargs...)
end

function save_themes(draw, name)
    for (theme_name, theme) in pairs(THEMES)
        savefig(draw(theme), joinpath(FIGURES, "$name-$theme_name.svg"))
    end
end

# The @example blocks of a page, run in a module of their own up to the one that defines `last_name`, so that a figure
# shows the data of the page without a copy of its code. The bindings are newer than this function: they are read in
# the latest world.
function page_module(page_name, block_name, last_name)
    page = read(joinpath(@__DIR__, "src", page_name), String)
    # not the name of the block alone: a page may give it to a variable, and a module has its own name as a constant
    example = Module(Symbol(block_name, :_page))
    for block in eachmatch(Regex("```@example $block_name\\r?\\n(.*?)```", "s"), page)
        Base.include_string(example, block.captures[1])
        Base.invokelatest(isdefined, example, last_name) && break
    end
    return example
end
"The variables `names` of a page, as a named tuple."
from_page(page, names...) = Base.invokelatest(() -> NamedTuple{names}(map(name -> getfield(page, name), names)))

const S0, r, d = 100.0, 0.02, 0.01
const und = Underlying(S0, d)
const zero_rate = ZeroRate(r)

# The picture of the home page, an SVG written by hand, from the prices of the @example block of index.md, as implied volatilities
function hero_svg(theme, page)
    W, H, left, right, top, bottom = 960, 720, 84, 800, 60, 630
    n = length(page.strikes)
    smiles = [blsimpv.(S0, page.strikes, r, T, page.prices[(n * (i - 1) + 1):(n * i)], d, page.is_call) for (i, T) in enumerate(page.maturities)]
    low, high = floor(20 * minimum(minimum, smiles)) / 20, ceil(20 * maximum(maximum, smiles)) / 20
    px(K) = left + (K - 80) / 40 * (right - left)
    py(v) = bottom - (v - low) / (high - low) * (bottom - top)
    label(x, y, s; size = 20, colour = theme.muted, anchor = "middle") = @sprintf("<text x=\"%.1f\" y=\"%.1f\" fill=\"%s\" font-size=\"%d\" text-anchor=\"%s\">%s</text>", x, y, colour, size, anchor, s)
    io = IOBuffer()
    print(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" viewBox="0 0 $W $H" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif">""")
    print(io, label(left - 60, 32, "implied volatility"; anchor = "start"))
    for v = low:0.05:(high+0.001)
        print(io, @sprintf("<line x1=\"%d\" x2=\"%d\" y1=\"%.1f\" y2=\"%.1f\" stroke=\"%s\"/>", left, right, py(v), py(v), theme.grid), label(left - 12, py(v) + 7, "$(round(Int, 100v))%"; anchor = "end"))
    end
    for K = 80:10:120
        print(io, label(px(K), bottom + 34, string(K)))
    end
    print(io, label((left + right) / 2, bottom + 72, "strike, for a spot of 100"))
    time_of(T) = T < 1 ? "$(round(Int, 12T)) month$(round(Int, 12T) == 1 ? "" : "s")" : "$(round(Int, T)) year$(T == 1 ? "" : "s")"
    # one hue, from the short maturity to the long one: the lines are ordered; the last label is apart from its neighbours
    ends = [py(last(s)) for s in smiles]
    places = sort(ends)
    for k = 2:length(places)
        places[k] = max(places[k], places[k-1] + 24)
    end
    ranks = invperm(sortperm(ends))
    colours = (theme.series[3], theme.series[1], theme.series[2], theme.quiet)
    for (k, T) in enumerate(page.maturities)
        points = join((@sprintf("%.1f,%.1f", px(K), py(v)) for (K, v) in zip(page.strikes, smiles[k])), " ")
        print(io, "<polyline points=\"$points\" fill=\"none\" stroke=\"$(colours[k])\" stroke-width=\"4\" stroke-linejoin=\"round\"/>")
        for (K, v) in zip(page.strikes, smiles[k])
            print(io, @sprintf("<circle cx=\"%.1f\" cy=\"%.1f\" r=\"5\" fill=\"%s\"/>", px(K), py(v), colours[k]))
        end
        print(io, label(right + 14, places[ranks[k]] + 7, time_of(T); anchor = "start", colour = theme.text))
    end
    print(io, "</svg>")
    return String(take!(io))
end
let page = from_page(page_module("index.md", "home", :check), :maturities, :strikes, :is_call, :prices)
    for (name, theme) in pairs(THEMES)
        write(joinpath(FIGURES, "hero-$name.svg"), hero_svg(theme, page))
    end
end

# models.md: what a smile looks like at one month and at one year, in a model with jumps, in one of small jumps, and in Heston
save_themes("smiles") do theme
    models = ("Merton" => MertonProcess(0.15, 0.5, -0.1, 0.15), "Variance Gamma" => VarianceGammaProcess(0.18, -0.15, 0.2), "Heston" => HestonProcess(0.4, 0.2, 0.0, 1.5, -0.7, 0.04))
    strikes = collect(80.0:120.0)
    panels = map((("one month", 1 / 12), ("one year", 1.0))) do (title, T)
        p = base_plot(theme; title = "Implied volatility, $title", xlabel = "strike", ylims = (0.1, 0.5), yticks = (0.1:0.1:0.5, string.(10:10:50, "%")), legend = T < 1 ? :topright : false)
        for (j, (name, model)) in enumerate(models)
            calls = strikes .>= S0
            prices = pricer(model, und, zero_rate, CosMethod(1e-10), EuropeanOptionSmile(T, strikes, calls))
            vols = blsimpv.(S0, strikes, r, T, prices, d, calls)
            plot!(p, strikes, vols; label = nothing, color = theme.series[j], linewidth = 2)
            scatter!(p, strikes[1:5:end], vols[1:5:end]; label = name, color = theme.series[j], marker = MARKERS[j], markersize = 5, markerstrokewidth = 0)
        end
        p
    end
    plot(panels...; layout = (1, 2), size = (820, 340), background_color = :transparent)
end

# methods.md: the error against the formula of Black and Scholes by the evaluations of the exponent, down to the rounding of a price
save_themes("convergence") do theme
    option, model = EuropeanOption(1.0, 105.0), BlackScholesProcess(0.2)
    exact = blsprice(S0, 105.0, r, 1.0, 0.2, d)
    error_of(method) = max(abs(pricer(model, und, zero_rate, method, option) - exact), eps(S0))
    # LewisMethod evaluates the exponent on the nodes in [0, A] only
    families = ("CosMethod" => [(n + 1, CosMethod(n)) for n in 2 .^ (3:10)], "LewisMethod" => [(n ÷ 2, LewisMethod(100.0, n)) for n in 2 .^ (4:11)], "CarrMadanMethod" => [(2^n, CarrMadanMethod(100.0, n)) for n = 3:10])
    p = base_plot(theme; title = "Error of one price, against the formula", xlabel = "evaluations of the model", xscale = :log10, yscale = :log10, legend = :bottomleft, yticks = 10.0 .^ (-12:3:0), xlims = (1, 1500), xticks = ([10, 100, 1000], ["10", "100", "1000"]), ylims = (1e-14, 1e2), size = (760, 340))
    for (j, (name, family)) in enumerate(families)
        plot!(p, first.(family), [error_of(method) for (_, method) in family]; label = name, color = theme.series[j], linewidth = 2, marker = MARKERS[j], markersize = 5, markerstrokewidth = 0)
    end
    p
end

# densities.md, on a logarithmic scale that shows the tails
save_themes("densities") do theme
    y = range(-1.0, 0.8, length = 801)
    p = base_plot(theme; title = "Density of the log-return at one year", xlabel = "log-return", yscale = :log10, ylims = (1e-6, 10), yticks = 10.0 .^ (-6:2:0), legend = :topleft, size = (760, 340))
    for (j, (name, model)) in enumerate(("Black–Scholes" => BlackScholesProcess(0.2), "Merton" => MertonProcess(0.15, 0.5, -0.1, 0.15), "Heston" => HestonProcess(0.6, 0.2, 0.0, 1.5, -0.7, 0.04)))
        values = [v > 1e-7 ? v : NaN for v in FinancialFFT.density(model, und, zero_rate, FFTDensityInverter(), 1.0).(y)]
        plot!(p, y, values; label = nothing, color = theme.series[j], linewidth = 2)
        scatter!(p, y[41:60:end], values[41:60:end]; label = name, color = theme.series[j], marker = MARKERS[j], markersize = 5, markerstrokewidth = 0)
    end
    p
end

# ---------- Times ----------

const MEASURED = TOML.parsefile(joinpath(@__DIR__, "src", "assets", "measurements.toml"))
measured_note() = HTML("<p class=\"fc-machine\">Measured on $(MEASURED["measured"]) with $(MEASURED["versions"]) on a laptop ($(MEASURED["cpu"])).</p>")
time_text(t) = string(t)

"Horizontal bars with their value at the end: no axis, a colour for each bar."
function bars(theme, names, values; title, colors, text_of = time_text, kwargs...)
    n = length(names)
    p = base_plot(theme; title, legend = false, grid = false, xticks = false, xaxis = false, yticks = (1:n, names), yflip = true, ylims = (0.4, n + 0.6), xlims = (0, 1.35 * maximum(values)), tickfontsize = 10, kwargs...)
    bar!(p, 1:n, values; orientation = :horizontal, bar_width = 0.5, color = colors, linewidth = 0)
    for (i, x) in enumerate(values)
        annotate!(p, muladd(0.02, maximum(values), x), i, text(text_of(x), 10, theme.text, :left))
    end
    return p
end

save_themes("gradients") do theme
    measured = MEASURED["gradient"]
    panels = map((("Times one price, 7 inputs", measured["price_7_inputs"]), ("Times one smile, 101 inputs", measured["smile_101_strikes"]))) do (title, ratios)
        bars(theme, measured["packages"], Float64.(ratios); title, colors = [x == minimum(ratios) ? theme.series[1] : theme.quiet for x in ratios], text_of = x -> @sprintf("%.1f", x))
    end
    plot(panels...; layout = (1, 2), size = (820, 230), background_color = :transparent, left_margin = 9Plots.mm)
end

# ---------- truncation_range.md ----------

# Parameters chosen for visibly different shapes, not calibrated to a market.
showcase_models() = ["Black Scholes" => BlackScholesProcess(0.2), "Merton" => MertonProcess(0.15, 0.5, -0.1, 0.15), "Kou" => KouProcess(0.15, 1.0, 0.3, 20.0, 10.0), "Variance Gamma" => VarianceGammaProcess(0.2, -0.15, 0.2), "NIG" => NormalInverseGaussianProcess(0.15, -0.3, 0.5), "Heston" => HestonProcess(0.4, 0.2, 0.0, 1.5, -0.7, 0.04)]

# The Chernoff bound of the lower tail of the log-return, t(s) = (κ(s) - log ε) / s for the exponent κ(s) = log E[exp(-s X)]:
# every s gives a valid distance, the range uses the minimum (marked, as the search of the package finds it). The curves
# stop at the exponential moment bound, where κ, and t, become infinite.
function chernoff_figure(theme)
    T, log_ε = 1.0, log(1e-14)
    p = base_plot(theme; title = "Chernoff bound of the lower tail at T = 1, ε = 1e-14", xlabel = "s", ylabel = "t(s), distance below the drift", xscale = :log10, xlims = (1, 100), xticks = ([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"]), ylims = (0, 14), legend = :outerright, size = (900, 430))
    for (j, (name, model)) in enumerate(showcase_models())
        exponent = FinancialFFT.TailExponent(model, T, -1)
        s_end = min(FinancialFFT.exponential_moment_bound(exponent) * (1 - 1e-9), 100.0)
        s = exp.(range(0.0, log(s_end), length = 600))
        plot!(p, s, FinancialFFT.compute_ts.(s, Ref(exponent), log_ε); label = nothing, color = theme.series[j], linewidth = 2)
        s_opt = FinancialFFT.chernoff_optimum(exponent, log_ε, 1.0, sqrt(eps()))
        scatter!(p, [s_opt], [FinancialFFT.compute_ts(s_opt, exponent, log_ε)]; label = name, color = theme.series[j], marker = MARKERS[j], markersize = 6, markerstrokewidth = 0)
    end
    return p
end
save_themes(chernoff_figure, "chernoff")
