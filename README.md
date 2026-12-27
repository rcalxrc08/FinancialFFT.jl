# FinancialFFT.jl <img src="etc/logo.png" width="40">  

[![](https://img.shields.io/badge/docs-dev-blue.svg)](https://rcalxrc08.github.io/FinancialFFT.jl/)
[![codecov](https://codecov.io/gh/rcalxrc08/FinancialFFT.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/rcalxrc08/FinancialFFT.jl)
[![CI](https://github.com/rcalxrc08/FinancialFFT.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/rcalxrc08/FinancialFFT.jl/actions/workflows/CI.yml)
[![Aqua](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

Fourier option pricing in Julia: FFT, COS, Lewis and Carr–Madan methods for European options under Lévy and stochastic-volatility models (Heston, Variance Gamma, Normal Inverse Gaussian, Merton, Kou). It extends [FinancialMonteCarlo.jl](https://github.com/rcalxrc08/FinancialMonteCarlo.jl) with new methods of `pricer`.

It currently contains the following capabilities:

- Support for the following Pricing Methods:
    - Lewis
    - COS
    - Carr-Madan
    - Carr-Madan-Lewis
    - Lewis on the difference from Black–Scholes (`ControlVariate`), with fewer nodes ([details](https://rcalxrc08.github.io/FinancialFFT.jl/methods/#Control-variate))
    - COS density (`CosDensityMethod`)
    - FFT density inversion (`FFTDensityInverter`)
- No range parameter for COS and the densities: the truncation range comes from a Chernoff bound on the tails of the model ([theory](https://rcalxrc08.github.io/FinancialFFT.jl/methods/#Truncation-range))
- Lewis, COS, Carr-Madan and Carr-Madan-Lewis parameters chosen from a price tolerance, `LewisMethod(1e-8)`, `CosMethod(1e-8)`, `CarrMadanMethod(1e-8)` ([details](https://rcalxrc08.github.io/FinancialFFT.jl/methods/#Parameters-from-a-tolerance)); `CosMethod(1e-8; gradient_tolerance = 1e-8)` covers the first derivatives too
- Densities of the log-return, for the likelihood ratio method and Vibrato (`density`):
    - FFT inversion of the characteristic function (`FFTDensityInverter`)
    - COS expansion (`CosDensityMethod`)
- Support for the following Single Name Models:
    - Black Scholes
    - Heston
    - Kou
    - Merton
    - Normal Inverse Gaussian
    - Variance Gamma
- Support for non constant zero rates and dividends
- Prices in the floating-point type of the inputs: Float32, Float64, BigFloat, DoubleFloats, …
- A worked calibration of Heston to implied volatilities, with the sensitivities of the calibrated parameters to the quotes ([Calibration](https://rcalxrc08.github.io/FinancialFFT.jl/calibration/))
- Support for the following Option families:
    - European Options
    - Binary European Options
    - Smiles of both (several strikes, one maturity) and surfaces (a smile per maturity)

Currently supports [DualNumbers.jl](https://github.com/JuliaDiff/DualNumbers.jl), [HyperDualNumbers.jl](https://github.com/JuliaDiff/HyperDualNumbers.jl), [TaylorSeries.jl](https://github.com/JuliaDiff/TaylorSeries.jl), [ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl), [ReverseDiff.jl](https://github.com/JuliaDiff/ReverseDiff.jl), [Zygote.jl](https://github.com/FluxML/Zygote.jl), [Mooncake.jl](https://github.com/chalk-lab/Mooncake.jl) and [Enzyme.jl](https://github.com/EnzymeAD/Enzyme.jl)
for Automatic Differentiation (where it makes sense), see the [limitations](https://rcalxrc08.github.io/FinancialFFT.jl/ad/#Known-limitations) and [which back-end to use](https://rcalxrc08.github.io/FinancialFFT.jl/ad/#Choosing-a-back-end), and GPU execution through [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl), where ForwardDiff.jl, Zygote.jl and Mooncake.jl differentiate the prices.

## How to Install
The package needs Julia 1.10 or later. It is in a custom registry, with FinancialMonteCarlo.jl. To install them simply type on the Julia REPL the following:
```julia
] registry add https://github.com/rcalxrc08/LocalRegistry.git
] add FinancialFFT, FinancialMonteCarlo
```
## How to Test
After the installation, to test the package type on the Julia REPL the following:
```julia
] test FinancialFFT
```
The whole suite takes 20 to 50 minutes; `Pkg.test("FinancialFFT"; test_args = ["black_scholes"])` runs one part of it (the files `test/*_test.jl`), and `["gpu"]` the tests on a CUDA GPU.
## Hello World: Pricing European Call Option in Black Scholes Model
The following example shows how to price a european call option with underlying varying according to the Black Scholes Model, given the volatility:
```julia
#Import the Packages
using FinancialFFT, FinancialMonteCarlo;

#Define Spot Datas
S0=100.0;
K=100.0;
r=0.02;
T=1.0;
d=0.01;
#Define Model Parameters
σ=0.2;
#Build the Structs
A = 600.0;
N = 18;
method_cm = CarrMadanMethod(A, N); #Configurator
zeroRate=ZeroRate(r);
underlying=Underlying(S0,d); #Underlying relative data

#Define The Option
EU_payoff=EuropeanOption(T,K)
#Define the Model
Model=BlackScholesProcess(σ);

#Price
@show EuPrice=pricer(Model,underlying,zeroRate,method_cm,EU_payoff);
```

## Execution modes
The execution mode is part of the method, as in FinancialMonteCarlo.jl (`mode` keyword of every constructor, default `SerialMode()`); with CUDA.jl loaded the same call runs on the GPU:
```julia
using CUDA
pricer(Model, underlying, zeroRate, CarrMadanMethod(A, N; mode = CudaMode()), EU_payoff)
```
`FinancialMonteCarlo.with_mode(method, mode)` gives a copy of a method in another mode.

## Curve Support
Non constant zero rates and dividend are managed.
An implied curve is built at time zero, such implied curve is able to return the right implied zero/dividend at a given time,
Without the need to carry the integral structure of the curve.
No support for multicurrency.