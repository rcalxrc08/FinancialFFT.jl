# Choose a model

A model is a type of [FinancialMonteCarlo.jl](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/manual/models/), whose page says what each parameter means. For a smile, choose by what the market shows:

- **The same volatility for every strike**: Black–Scholes, `BlackScholesProcess(σ)`
- **A steep smile at short maturities, from rare jumps**: Merton, `MertonProcess(σ, λ, μ_jump, σ_jump)`, or Kou, `KouProcess(σ, λ, p, λ₊, λ₋)`, where the jumps up and down have different sizes
- **The same, from many small jumps**: `VarianceGammaProcess(σ, θ, κ)` or `NormalInverseGaussianProcess(σ, θ, κ)`, with three parameters
- **A smile that stays at long maturities**: Heston, `HestonProcess(σ, σ₀, λ, κ, ρ, θ)`, where the volatility moves
- **A smile at one maturity, with a formula**: `LogNormalMixture(η, w)`, see [FinancialClosedForms.jl](https://rcalxrc08.github.io/FinancialClosedForms.jl/)

![Smiles of three models at one year and at one month](assets/figures/smiles-light.svg)![Smiles of three models at one year and at one month](assets/figures/smiles-dark.svg)

Heston bends less than the models with jumps when the maturity is one month. [Characteristic exponents](exponents.md#Skewness-and-kurtosis) explains it.

## Rates and dividends that change in time

`ZeroRate(r)` and `Underlying(S, d)` take one number, or a curve:

```@example models
using FinancialFFT, FinancialMonteCarlo

model, option = MertonProcess(0.15, 0.5, -0.1, 0.15), EuropeanOption(1.0, 100.0)
curve = ZeroRate(ImpliedCurve([0.01, 0.02], [0.5, 1.0]))
pricer(model, Underlying(100.0, 0.01), curve, CosMethod(1e-6), option)
```

There is one currency only.

## Add a model

A method needs one function of the model: its [characteristic exponent](exponents.md), for a time of one year and without the drift. This is Black–Scholes written again:

```@example models
struct MyProcess{T} <: FinancialMonteCarlo.LevyProcess
    σ::T
end
# at one point, and at every point of an array
FinancialFFT.characteristic_exponent_i(z, model::MyProcess) = model.σ^2 * z^2 / 2
FinancialFFT.characteristic_exponent_vi(z, model::MyProcess) = @. model.σ^2 * z^2 / 2

und, rate, method = Underlying(100.0, 0.01), ZeroRate(0.02), CosMethod(1e-6)
[pricer(m, und, rate, method, option) for m in (MyProcess(0.2), BlackScholesProcess(0.2))]
```

- `z` can be a real or a complex number, or the number of a differentiation package. Write no type for it
- **If large moves are not too rare, say where the moments end.** When ``E[e^{s X}]`` is infinite from some ``s`` on, as with jumps of exponential size, define `FinancialFFT.exponential_moment_bound(model, side)`, with `side` 1 for gains and -1 for losses. Without it the package takes all the moments as finite, and the error can be larger than the tolerance
- A model that is not a Lévy process, such as Heston, has no exponent for one year. Define the two functions with the maturity as a third argument

### Martingale correction

Do not put a drift in the exponent. The methods add the rate, the dividend and the correction ``-\psi(1)``, which makes the discounted price a martingale. [Characteristic exponents](exponents.md#The-drift-of-each-model) has the value for each model.
