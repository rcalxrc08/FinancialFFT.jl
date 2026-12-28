# Formulas of the documentation, generated with Symbolics at build time from the characteristic exponents of the package
# (FinancialFFT.characteristic_exponent_i): no derived formula is typed by hand, and each one is checked numerically
# against the package before it is shown. Each function returns Markdown, for an @eval block of the pages. The same
# approach as the formulas of VibratoMonteCarlo.jl (docs/formulas.jl there).
using Symbolics, Latexify, Markdown, FinancialMonteCarlo, FinancialFFT, TaylorSeries
const SymbolicUtils = Symbolics.SymbolicUtils

# Hooks for symbolic parameters only: the constructors of FinancialMonteCarlo check their domain (σ > 0, ...), which a
# symbolic condition cannot decide, exp_or_zero tests the size of its argument to flush tiny exponentials (#96), and the
# exponents of Variance Gamma and NIG are written for the reader, not as log1p and a quotient, their forms at a real
# argument (D-033).
FinancialMonteCarlo.check_domain(::Num, value, msg::AbstractString) = nothing
FinancialFFT.exp_or_zero(x::Num) = exp(x)
FinancialFFT.log_one_minus(x::Num) = log(1 - x)
FinancialFFT.one_minus_sqrt(x::Num) = 1 - sqrt(1 - x)

display_math(lines) = Markdown.parse(join(("```math\n$l\n```" for l in lines), "\n\n"))
markdown_table(header, rows) = Markdown.parse(join([header; collect(rows)], "\n"))
# Latexify writes the names with an underscore in \mathtt: back to subscripts.
latex(e) = replace(latexify(e, env = :raw, mult_symbol = ""), "\\mathtt{\\lambda\\_p}" => "\\lambda_+", "\\mathtt{\\lambda\\_m}" => "\\lambda_-", "\\mathtt{\\mu\\_J}" => "\\mu_J", "\\mathtt{\\sigma\\_J}" => "\\sigma_J")
# The shortest of some forms of the same expression: simplify joins fractions (good for polynomials), expand splits them
# (good for the partial fractions of Kou), and a fraction with both terms negative is written with both positive.
function flip_signs(e)
    x = Symbolics.unwrap(e)
    (SymbolicUtils.iscall(x) && SymbolicUtils.operation(x) === (/)) || return e
    numerator, denominator = SymbolicUtils.arguments(x)
    return simplify(-Symbolics.wrap(numerator)) / simplify(-Symbolics.wrap(denominator))
end
function shortest(forms...)
    candidates = Num[]
    for e in forms, f in (simplify(e), expand(e))
        push!(candidates, f, flip_signs(f))
    end
    return argmin(length ∘ latex, candidates)
end

@variables u σ λ μ_J σ_J p λ_p λ_m θ κ
# The Lévy processes of the package, with symbolic parameters and with the numbers of the examples and of the checks.
const levy = (
    (name = "Black–Scholes", constructor = "BlackScholesProcess(σ)", symbolic = BlackScholesProcess(σ), numeric = BlackScholesProcess(0.2)),
    (name = "Merton", constructor = "MertonProcess(σ, λ, μ_jump, σ_jump)", symbolic = MertonProcess(σ, λ, μ_J, σ_J), numeric = MertonProcess(0.2, 0.5, -0.1, 0.15)),
    (name = "Kou", constructor = "KouProcess(σ, λ, p, λ₊, λ₋)", symbolic = KouProcess(σ, λ, p, λ_p, λ_m), numeric = KouProcess(0.2, 1.0, 0.4, 10.0, 5.0)),
    (name = "Variance Gamma", constructor = "VarianceGammaProcess(σ, θ, κ)", symbolic = VarianceGammaProcess(σ, θ, κ), numeric = VarianceGammaProcess(0.2, -0.15, 0.2)),
    (name = "Normal Inverse Gaussian", constructor = "NormalInverseGaussianProcess(σ, θ, κ)", symbolic = NormalInverseGaussianProcess(σ, θ, κ), numeric = NormalInverseGaussianProcess(0.2, -0.1, 0.2)),
)
exponent(m, x = u) = FinancialFFT.characteristic_exponent_i(x, m.symbolic)
# The value of a symbolic expression at the parameters of the numeric model (substitute does not fold exp, log and sqrt
# of constants: the expression it leaves is evaluated).
function at_numeric(e, m)
    names = fieldnames(typeof(m.numeric))
    values = Dict(getfield(m.symbolic, n) => getfield(m.numeric, n) for n in names if getfield(m.symbolic, n) isa Num)
    return Core.eval(@__MODULE__, Symbolics.toexpr(substitute(e, values)))
end
# c_n = ψ⁽ⁿ⁾(0), the cumulants per unit of time, each checked against the Taylor coefficients of
# characteristic_exponent_i at 0 computed by TaylorSeries.
function cumulants(m, orders = 1:4)
    taylor = FinancialFFT.characteristic_exponent_i(Taylor1(Float64, maximum(orders)), m.numeric)
    return map(orders) do n
        c = substitute(expand_derivatives((Differential(u)^n)(exponent(m))), Dict(u => 0); fold = Val(true))
        @assert isapprox(at_numeric(c, m), factorial(n) * getcoeff(taylor, n); rtol = 1e-11, atol = 1e-14) "c_$n of $(m.name)"
        c
    end
end

# The table of the processes, with ψ(u) = characteristic_exponent_i(u, process) traced with symbolic parameters (the
# definition of each model, checked at u = 0.7 against the package).
function process_table()
    rows = map(levy) do m
        ψ = exponent(m)
        @assert isapprox(at_numeric(substitute(ψ, Dict(u => 0.7)), m), FinancialFFT.characteristic_exponent_i(0.7, m.numeric); rtol = 1e-13) "ψ of $(m.name)"
        "| $(m.name) | `$(m.constructor)` | ``" * latex(ψ) * "`` |"
    end
    heston = "| Heston | `HestonProcess(σ, σ₀, λ, κ, ρ, θ)` | not a Lévy process, see below |"
    mixture = "| Mixture of lognormals | `LogNormalMixture((η₁, …, ηₙ), (w₁, …, wₙ₋₁))` | not a Lévy process, see below |"
    return markdown_table(["| Process | Constructor | ``\\psi(u)`` |", "|:--|:--|:--|"], [collect(rows); heston; mixture])
end

# The correction of the simulations of FinancialMonteCarlo (compute_drift): it must be the same ψ(1), or the Monte Carlo
# and the Fourier prices of the same model would differ.
simulation_correction(m::BlackScholesProcess) = m.σ^2 / 2
simulation_correction(m::Union{MertonProcess, KouProcess}) = m.σ^2 / 2 + m.λ * FinancialMonteCarlo.compute_drift(m)
simulation_correction(m::Union{VarianceGammaProcess, NormalInverseGaussianProcess}) = FinancialMonteCarlo.compute_drift(m)
function martingale_corrections()
    lines = String[]
    for m in levy
        ψ1 = substitute(exponent(m), Dict(u => 1))
        @assert isapprox(at_numeric(ψ1, m), FinancialFFT.characteristic_exponent_i(1, m.numeric); rtol = 1e-13) "ψ(1) of $(m.name)"
        @assert isapprox(simulation_correction(m.numeric), FinancialFFT.characteristic_exponent_i(1, m.numeric); rtol = 1e-13) "the drift of the simulations of $(m.name)"
        push!(lines, "\\psi_{\\text{$(m.name)}}(1) = " * latex(ψ1))
    end
    return display_math(lines)
end

# The variance per unit of time c₂ and the shape of L_T: its skewness is s / √T and its excess kurtosis k / T, with
# s = c₃ / c₂^{3/2} and k = c₄ / c₂², checked against the Taylor coefficients.
function shapes()
    lines = String[]
    for m in levy
        c = cumulants(m)
        values = [at_numeric(x, m) for x in c]
        skewness = shortest(c[3] / c[2]^(3 // 2), shortest(c[3]) / shortest(c[2])^(3 // 2))
        kurtosis = shortest(c[4] / c[2]^2, shortest(c[4]) / shortest(c[2])^2)
        @assert isapprox(at_numeric(skewness, m), values[3] / values[2]^1.5; rtol = 1e-11, atol = 1e-14) "s of $(m.name)"
        @assert isapprox(at_numeric(kurtosis, m), values[4] / values[2]^2; rtol = 1e-11, atol = 1e-14) "k of $(m.name)"
        push!(lines, "\\text{$(m.name)}: \\quad \\begin{aligned} c_2 &= " * latex(shortest(c[2])) * " \\\\ s &= " * latex(skewness) * " \\\\ k &= " * latex(kurtosis) * " \\end{aligned}")
    end
    return display_math(lines)
end

# The arguments where the exponent stops being defined: of log and sqrt, and the denominators, that depend on u. The
# exponential moment E[e^{u L}] is finite on the interval around 0 where none of them vanishes.
function singular_arguments(e)
    found = Num[]
    function walk(x)
        x = Symbolics.unwrap(x)
        SymbolicUtils.iscall(x) || return
        op, args = SymbolicUtils.operation(x), SymbolicUtils.arguments(x)
        if op in (log, sqrt)
            push!(found, Symbolics.wrap(args[1]))
        elseif op === (/)
            push!(found, Symbolics.wrap(args[2]))
        elseif op === (^) && args[2] isa Number && args[2] < 0
            push!(found, Symbolics.wrap(args[1]))
        end
        foreach(walk, args)
    end
    walk(e)
    return filter(f -> any(isequal(Symbolics.unwrap(u)), Symbolics.get_variables(f)), found)
end
# The positive roots in u of an argument, a polynomial of degree one or two (from its Taylor coefficients at 0), at the
# numeric parameters. A root of a quadratic is written with its leading coefficient positive, with the full or the half
# linear coefficient, whichever is shorter.
function positive_roots(g, m)
    coefficient(n) = substitute(expand_derivatives((Differential(u)^n)(g)), Dict(u => 0); fold = Val(true)) / factorial(n)
    c0, c1, c2 = coefficient(0), coefficient(1), coefficient(2)
    @assert isequal(simplify(coefficient(3)), 0) "an argument of degree higher than two"
    if isequal(simplify(c2), 0)
        roots = [shortest(-c0 / c1)]
    else
        s = sign(at_numeric(c2, m))
        a, b, c = s * c2, s * c1, s * c0
        full(r) = (-b + r * sqrt(b^2 - 4 * a * c)) / (2 * a)
        half(r) = (-b / 2 + r * sqrt(b^2 / 4 - a * c)) / a
        roots = [argmin(length ∘ latex, (simplify(full(r)), simplify(half(r)))) for r in (1, -1)]
    end
    return filter(r -> at_numeric(r, m) > 0, roots)
end
# The strip -u₋ < u < u₊ of the finite exponential moments: on each side the nearest root of the singular arguments
# (u₋ from the exponent at -u), nothing on a side without roots. Checked against exponential_moment_bound, which bounds
# the truncation range of CosMethod and the damping of CarrMadanMethod.
function moment_strip(m)
    function bound(mul)
        roots = reduce(vcat, (positive_roots(g, m) for g in singular_arguments(exponent(m, mul * u))); init = Num[])
        b = isempty(roots) ? nothing : roots[argmin([at_numeric(r, m) for r in roots])]
        @assert isapprox(isnothing(b) ? Inf : at_numeric(b, m), FinancialFFT.exponential_moment_bound(m.numeric, mul); rtol = 1e-13) "the moment bound of $(m.name) for mul = $mul"
        return b
    end
    return bound(-1), bound(1)
end
function moment_strips()
    lines = map(levy) do m
        lower, upper = moment_strip(m)
        strip = isnothing(upper) ? "-\\infty < u < \\infty" : "-u_- < u < u_+, \\qquad u_- = " * latex(lower) * ", \\quad u_+ = " * latex(upper)
        "\\text{$(m.name)}: \\quad " * strip
    end
    return display_math(lines)
end
# Lee's moment formula: the slope of the implied total variance in the log-strike, beyond the last finite moment.
lee_slope(p) = isinf(p) ? zero(p) : 2 - 4 * (sqrt(p^2 + p) - p)
# The strip at the parameters of the examples, the wing slopes of Lee and the largest damping of CarrMadanMethod, which
# keeps E[S^(1 + α)] finite (carr_madan_damping, checked against (u₊ - 1) / 2).
function wing_table()
    rows = map(levy) do m
        lower, upper = FinancialFFT.exponential_moment_bound(m.numeric, -1), FinancialFFT.exponential_moment_bound(m.numeric, 1)
        damping = FinancialFFT.carr_madan_damping(m.numeric, 1.0, Inf)
        @assert isinf(upper) ? isinf(damping) : isapprox(damping, (upper - 1) / 2; rtol = 1e-14) "the damping cap of $(m.name)"
        number(x) = isinf(x) ? "``\\infty``" : string(round(x; sigdigits = 4))
        parameters = join((getfield(m.numeric, n) for n in fieldnames(typeof(m.numeric))), ", ")
        "| $(m.name) | `$(nameof(typeof(m.numeric)))($parameters)` | $(number(lower)) | $(number(upper)) | $(number(lee_slope(lower))) | $(number(lee_slope(upper - 1))) | $(number(damping)) |"
    end
    return markdown_table(["| Process | Example | ``u_-`` | ``u_+`` | ``\\beta_L`` | ``\\beta_R`` | largest ``\\alpha`` |", "|:--|:--|--:|--:|--:|--:|--:|"], rows)
end
