# Formulas of the documentation, generated with Symbolics at build time from the characteristic exponents of the package
# (FinancialFFT.characteristic_exponent_i): no derived formula is typed by hand, and each one is checked numerically
# against the package before it is shown. Each function returns Markdown with display math, for an @eval block of the
# pages. The same approach as the formulas of VibratoMonteCarlo.jl (docs/formulas.jl there).
using Symbolics, Latexify, Markdown, FinancialMonteCarlo, FinancialFFT, TaylorSeries

# Two hooks, for symbolic parameters only: the constructors of FinancialMonteCarlo check their domain (σ > 0, ...), which a
# symbolic condition cannot decide, and exp_or_zero tests the size of its argument to flush tiny exponentials (#96).
FinancialMonteCarlo.check_domain(::Num, value, msg::AbstractString) = nothing
FinancialFFT.exp_or_zero(x::Num) = exp(x)

display_math(lines) = Markdown.parse(join(("```math\n$l\n```" for l in lines), "\n\n"))
# Latexify writes the names with an underscore in \mathtt: back to subscripts.
latex(e) = replace(latexify(e, env = :raw, mult_symbol = ""), "\\mathtt{\\lambda\\_p}" => "\\lambda_+", "\\mathtt{\\lambda\\_m}" => "\\lambda_-", "\\mathtt{\\mu\\_J}" => "\\mu_J", "\\mathtt{\\sigma\\_J}" => "\\sigma_J")
# The shorter of two forms of the same expression: simplify joins fractions (good for polynomials), expand splits them
# (good for the partial fractions of Kou).
shortest(e) = argmin(length ∘ latex, (simplify(e), expand(e)))

@variables u σ λ μ_J σ_J p λ_p λ_m θ κ
# The Lévy processes of the package, with symbolic parameters and with numbers for the checks.
const levy = ((name = "Black–Scholes", symbolic = BlackScholesProcess(σ), numeric = BlackScholesProcess(0.2)), (name = "Merton", symbolic = MertonProcess(σ, λ, μ_J, σ_J), numeric = MertonProcess(0.2, 0.5, -0.1, 0.15)), (name = "Kou", symbolic = KouProcess(σ, λ, p, λ_p, λ_m), numeric = KouProcess(0.2, 1.0, 0.4, 10.0, 5.0)), (name = "Variance Gamma", symbolic = VarianceGammaProcess(σ, θ, κ), numeric = VarianceGammaProcess(0.2, -0.15, 0.2)), (name = "Normal Inverse Gaussian", symbolic = NormalInverseGaussianProcess(σ, θ, κ), numeric = NormalInverseGaussianProcess(0.2, -0.1, 0.2)))
# The value of a symbolic expression at the parameters of the numeric model (substitute does not fold exp, log and sqrt
# of constants: the expression it leaves is evaluated).
function at_numeric(e, model, symbolic)
    names = fieldnames(typeof(model))
    values = Dict(getfield(symbolic, n) => getfield(model, n) for n in names if getfield(symbolic, n) isa Num)
    return Core.eval(@__MODULE__, Symbolics.toexpr(substitute(e, values)))
end

# ψ(u) = characteristic_exponent_i(u, process), traced with symbolic parameters, and its value at u = 1, the
# martingale correction.
function characteristic_exponents()
    lines = String[]
    for m in levy
        ψ = FinancialFFT.characteristic_exponent_i(u, m.symbolic)
        @assert isapprox(at_numeric(substitute(ψ, Dict(u => 0.7)), m.numeric, m.symbolic), FinancialFFT.characteristic_exponent_i(0.7, m.numeric); rtol = 1e-13) "ψ of $(m.name)"
        push!(lines, "\\psi_{\\text{$(m.name)}}(u) = " * latex(ψ))
    end
    return display_math(lines)
end
# The correction of the simulations of FinancialMonteCarlo (compute_drift): it must be the same ψ(1), or the Monte Carlo
# and the Fourier prices of the same model would differ.
simulation_correction(m::BlackScholesProcess) = m.σ^2 / 2
simulation_correction(m::Union{MertonProcess, KouProcess}) = m.σ^2 / 2 + m.λ * FinancialMonteCarlo.compute_drift(m)
simulation_correction(m::Union{VarianceGammaProcess, NormalInverseGaussianProcess}) = FinancialMonteCarlo.compute_drift(m)
function martingale_corrections()
    lines = String[]
    for m in levy
        ψ1 = substitute(FinancialFFT.characteristic_exponent_i(u, m.symbolic), Dict(u => 1))
        @assert isapprox(at_numeric(ψ1, m.numeric, m.symbolic), FinancialFFT.characteristic_exponent_i(1, m.numeric); rtol = 1e-13) "ψ(1) of $(m.name)"
        @assert isapprox(simulation_correction(m.numeric), FinancialFFT.characteristic_exponent_i(1, m.numeric); rtol = 1e-13) "the drift of the simulations of $(m.name)"
        push!(lines, "\\psi_{\\text{$(m.name)}}(1) = " * latex(ψ1))
    end
    return display_math(lines)
end
# The cumulants per unit of time, c_n = ψ⁽ⁿ⁾(0), each checked against the Taylor coefficients of
# characteristic_exponent_i at 0 computed by TaylorSeries.
function cumulants(orders = 1:4)
    lines = String[]
    for m in levy
        ψ = FinancialFFT.characteristic_exponent_i(u, m.symbolic)
        taylor = FinancialFFT.characteristic_exponent_i(Taylor1(Float64, maximum(orders)), m.numeric)
        cs = map(orders) do n
            c = shortest(substitute(expand_derivatives((Differential(u)^n)(ψ)), Dict(u => 0); fold = Val(true)))
            @assert isapprox(at_numeric(c, m.numeric, m.symbolic), factorial(n) * getcoeff(taylor, n); rtol = 1e-11, atol = 1e-14) "c_$n of $(m.name)"
            "c_{$n} &= " * latex(c)
        end
        push!(lines, "\\text{$(m.name)}: \\quad \\begin{aligned} " * join(cs, " \\\\ ") * " \\end{aligned}")
    end
    return display_math(lines)
end
