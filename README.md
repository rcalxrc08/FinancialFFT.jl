# FinancialFFT.jl <img src="etc/logo.png" width="40">  

[![](https://img.shields.io/badge/docs-dev-blue.svg)](https://rcalxrc08.github.io/FinancialFFT.jl/)
[![codecov](https://codecov.io/gh/rcalxrc08/FinancialFFT.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/rcalxrc08/FinancialFFT.jl)
[![CI](https://github.com/rcalxrc08/FinancialFFT.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/rcalxrc08/FinancialFFT.jl/actions/workflows/CI.yml)
[![Aqua](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

FinancialFFT.jl prices European options in models that have no simple formula, such as Heston, Merton or Variance Gamma. It works with the Fourier transform of the model, so there is no simulation and no noise. You give the largest error that you accept, and it chooses the rest.

```julia
using FinancialFFT, FinancialMonteCarlo

und, rate = Underlying(100.0, 0.01), ZeroRate(0.02)     # spot and dividend yield, rate
model = HestonProcess(0.6, 0.2, 0.0, 1.5, -0.7, 0.04)
smile = EuropeanOptionSmile(1.0, [80.0, 100.0, 120.0], [false, true, true])

pricer(model, und, rate, CosMethod(1e-6), smile)        # every price with an error below 1e-6
```

It adds methods to the `pricer` of [FinancialMonteCarlo.jl](https://github.com/rcalxrc08/FinancialMonteCarlo.jl), which has the models and the contracts.

## Install

You need Julia 1.11 or later. The package is in a registry of its own, which you add once:

```julia-repl
pkg> registry add https://github.com/rcalxrc08/LocalRegistry.git
pkg> add FinancialFFT FinancialMonteCarlo
```

## What it does

- **Contracts:** European options and options that pay 1, alone, in a smile or in a surface. [Price a smile or a surface](https://rcalxrc08.github.io/FinancialFFT.jl/payoffs/)
- **Models:** Black–Scholes, Merton, Kou, Variance Gamma, Normal Inverse Gaussian, Heston, lognormal mixtures, and [yours](https://rcalxrc08.github.io/FinancialFFT.jl/models/#Add-a-model)
- **Methods:** COS, Lewis, Carr–Madan and a control variate. [Choose a method](https://rcalxrc08.github.io/FinancialFFT.jl/methods/)
- **Derivatives**, also those of a binary option, with eight packages. [Choose a differentiation package](https://rcalxrc08.github.io/FinancialFFT.jl/ad/)
- **The density of the return**, for likelihood ratio methods. [Get the density](https://rcalxrc08.github.io/FinancialFFT.jl/densities/)
- **Float32, BigFloat and GPUs.** [Use a GPU, or other number types](https://rcalxrc08.github.io/FinancialFFT.jl/gpu/)

[Error control](https://rcalxrc08.github.io/FinancialFFT.jl/error_control/) proves how a tolerance becomes the size of a sum, and [The Dual Spectral Theorem](https://rcalxrc08.github.io/FinancialFFT.jl/spectral/) how one price gives its derivatives of any order.

To fit a model to quotes use [FinancialCalibrator.jl](https://github.com/rcalxrc08/FinancialCalibrator.jl), and for barrier, Asian or American options a simulation of FinancialMonteCarlo.jl.

## Test

`Pkg.test("FinancialFFT")` takes 20 to 50 minutes. `Pkg.test("FinancialFFT"; test_args = ["black_scholes"])` runs one part, a file of `test/`, and `["gpu"]` the tests on a GPU.
