```@raw html
<div class="fc-hero fc-hero-wide">
<div class="fc-hero-text">
```

# Option prices with the error that you choose

```@raw html
<p class="fc-lede">Models such as Heston, Merton or Variance Gamma have no simple formula for an option, but they have one for its Fourier transform. FinancialFFT.jl turns it into prices. You give the largest error that you accept, and it chooses the rest. There is no simulation and no noise.</p>
<nav class="fc-cta" aria-label="Start here">
<a class="fc-btn fc-btn-primary" href="methods/">Choose a method</a>
<a class="fc-btn" href="https://github.com/rcalxrc08/FinancialFFT.jl">View the source on GitHub</a>
</nav>
</div>
<div class="fc-pair">
<div class="fc-pair-code">
```

```@example home
using FinancialFFT, FinancialMonteCarlo

# an asset, a rate and the model of Heston
und, rate = Underlying(100.0, 0.01), ZeroRate(0.02)
model = HestonProcess(0.6, 0.2, 0.0, 1.5, -0.7, 0.04)

# 21 strikes at each of four maturities
maturities = [1 / 12, 0.25, 1.0, 3.0]
strikes = collect(80.0:2.0:120.0)
is_call = strikes .>= 100
surface = EuropeanOptionSurface(maturities,
    fill(strikes, 4), fill(is_call, 4))

# every price with an error below 1e-6
prices = pricer(model, und, rate, CosMethod(1e-6), surface)

# the difference from another method, in 84 prices
check = pricer(model, und, rate, LewisMethod(1e-10), surface)
maximum(abs, prices - check)
```

```@raw html
</div>
<figure class="fc-pair-figure">
<img src="assets/figures/hero-dark.svg" width="960" height="720" alt="Four smiles of implied volatility in one model: steep at one month, almost flat at three years.">
<img src="assets/figures/hero-light.svg" width="960" height="720" alt="Four smiles of implied volatility in one model: steep at one month, almost flat at three years.">
<figcaption>The 84 prices as implied volatilities, one line for each maturity. The smile is steep for a short maturity and becomes flat with time.</figcaption>
</figure>
</div>
</div>
```

The code on this page runs each time the site is built, and the picture shows its result.

## Install

You need Julia 1.11 or later. The package is in a registry of its own, which you add once. Type `]` in the Julia prompt, then:

```julia-repl
pkg> registry add https://github.com/rcalxrc08/LocalRegistry.git
pkg> add FinancialFFT FinancialMonteCarlo
```

## What it does

### One tolerance for every model

The same number works in all the models, for a call, a put or an option that pays 1. Only the model changes:

```@example home
option = EuropeanOption(1.0, 110.0)
models = (MertonProcess(0.15, 0.5, -0.1, 0.15), VarianceGammaProcess(0.2, -0.15, 0.2), model)
[pricer(m, und, rate, CosMethod(1e-6), option) for m in models]
```

### The same call as a simulation

The models and the contracts are those of [FinancialMonteCarlo.jl](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/). To go from a simulation to a Fourier method, change the method:

```@example home
merton = first(models)
simulation = MonteCarloConfiguration(100_000, 1)
pricer(merton, und, rate, simulation, option), pricer(merton, und, rate, CosMethod(1e-6), option)
```

### The Greeks, also those of a binary option

Any of eight packages for automatic differentiation works, such as ForwardDiff. There is no noise, so the gamma of an option that pays 1 is as good as the others:

```@example home
using ForwardDiff
pays_one = BinaryEuropeanOption(1.0, 110.0)
binary(S) = pricer(model, Underlying(S, 0.01), rate, CosMethod(1e-6), pays_one)
delta(S) = ForwardDiff.derivative(binary, S)
delta(100.0), ForwardDiff.derivative(delta, 100.0)
```

### The density of the return

`density` gives the probability density of ``\log(S_T / S_0)`` as a function, in models where no formula exists. See [Get the density](densities.md).

## Is it for you?

It is, if you price European options in a model with jumps or a volatility that moves: one, a smile, or thousands in a calibration.

It is not for:

- **Barrier, Asian or American options**: simulate them with [FinancialMonteCarlo.jl](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/)
- **Black–Scholes and lognormal mixtures**: they work here too, but [FinancialClosedForms.jl](https://rcalxrc08.github.io/FinancialClosedForms.jl/) has their formulas
- **Fitting a model to quotes**: [FinancialCalibrator.jl](https://rcalxrc08.github.io/FinancialCalibrator.jl/) does it with the methods of this package

## Where to go next

- To know which method to use, and what its tolerance means: [Choose a method](methods.md)
- To choose a model, or write yours: [Choose a model](models.md)
- To differentiate: [Choose a differentiation package](ad.md)
- To know why the error is below the tolerance: [Error control](error_control.md)
- To get Greeks of any order in one pass: [The Dual Spectral Theorem](spectral.md)
