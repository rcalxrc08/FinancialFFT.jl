# API

Every exported name, and the functions that the guides use.

```@index
```

## Methods

```@docs
LewisMethod
CosMethod
FinancialFFT.cos_fixed_method
CarrMadanLewisMethod
CarrMadanMethod
ControlVariate
CosDensityMethod
FFTDensityInverter
```

## Densities

```@docs
density
FinancialFFT.density_values
FinancialFFT.AbstractDensity
FinancialFFT.FFTDensity
FinancialFFT.CosDensity
```

## Pricing

```@docs
pricer(::FinancialMonteCarlo.BaseProcess, ::FinancialMonteCarlo.AbstractUnderlying, ::FinancialMonteCarlo.AbstractZeroRateCurve, ::LewisMethod{<:FinancialFFT.QuadratureGrid}, ::FinancialFFT.FourierPayoff)
```

[Plans](plans.md) (`init`, `solve`, `with_model`, `with_market`) are functions of
[FinancialMonteCarlo.jl](https://rcalxrc08.github.io/FinancialMonteCarlo.jl/), exported by it.
