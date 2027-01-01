# Choose a method

Use `CosMethod(1e-6)`. The number is the largest error of a price, in the unit of the price, and the package chooses everything else. The other methods are for the cases in this list.

- **One option, a smile or a surface**: `CosMethod(ε)`
- **To check another method**: `LewisMethod(ε)`, which works in a different way, with a small `ε`
- **Thousands of strikes at one maturity**: `CarrMadanLewisMethod(ε)`, whose time hardly grows with the strikes
- **The same strikes again and again**, as in a calibration: any of them in a [plan](plans.md), and maybe a [control variate](#Control-variate)
- **The density of the return**: [`FFTDensityInverter()`](densities.md)

```@example methods
using FinancialFFT, FinancialMonteCarlo, FinancialToolbox

S0, r, d, T = 100.0, 0.02, 0.01, 1.0
und, rate = Underlying(S0, d), ZeroRate(r)
heston = HestonProcess(0.6, 0.2, 0.0, 1.5, -0.7, 0.04)
smile = EuropeanOptionSmile(T, [80.0, 100.0, 120.0], [false, true, true])
methods = (CosMethod(1e-6), LewisMethod(1e-6), CarrMadanLewisMethod(1e-6))
reduce(hcat, [pricer(heston, und, rate, method, smile) for method in methods])
```

Each column is a method. They agree to the tolerance.

## What the tolerance means

The error of each price of the smile is below `ε`. Here it is measured against the formula, in Black–Scholes:

```@example methods
strikes = collect(50.0:5.0:200.0)
many = EuropeanOptionSmile(T, strikes, fill(true, 31))
exact = blsprice.(S0, strikes, r, T, 0.2, d)
error_of(method) = maximum(abs, pricer(BlackScholesProcess(0.2), und, rate, method, many) - exact)
[error_of(CosMethod(ε)) for ε in (1e-3, 1e-6, 1e-9)]
```

Four things to know:

- **It is for prices, not for derivatives.** See [the next section](#Accuracy-of-the-derivatives)
- **It is a careful estimate, not a proof for every case.** One part of the error is bounded and the other is estimated. [Error control](error_control.md#Proved-and-estimated) says which
- **Do not go below the rounding.** In `Float64`, with a spot of 100, that is about `1e-13`
- **Some laws are too rough.** In Variance Gamma with a maturity of a few weeks, `LewisMethod(1e-6)` throws an `ArgumentError`, because it would need millions of points. `CosMethod(1e-6)` still works there

## Accuracy of the derivatives

The derivatives of a price err more than the price. In tests on all the models the error of ``\theta\, \partial V / \partial \theta`` was up to 55 times `ε`. Ask for it directly with `gradient_tolerance`:

```@example methods
using ForwardDiff
parameters = [0.6, 0.2, 1.5, -0.7, 0.04]
sensitivities(method) = ForwardDiff.jacobian(parameters) do p
    pricer(HestonProcess(p[1], p[2], 0.0, p[3], p[4], p[5]), und, rate, method, smile)
end
reference = sensitivities(CosMethod(2^12))
derivative_error(method) = maximum(abs, (sensitivities(method) - reference) .* parameters')
derivative_error(CosMethod(1e-6)), derivative_error(CosMethod(1e-6; gradient_tolerance = 1e-6))
```

It covers first derivatives. For second derivatives use a smaller number. In Variance Gamma with a short maturity it can throw an `ArgumentError`: there the series of the derivative does not converge, and the derivatives without `gradient_tolerance` are wrong too.

## Parameters from a tolerance

Each method replaces an integral by a sum, and the tolerance sets two things: where the sum stops, and how dense or how wide it is.

- **`CosMethod`** writes the density as a series of cosines on an interval. `ε` gives the interval, from the tails of the model, and the number of terms
- **`LewisMethod`** adds the values of an integral at equal steps. `ε` gives the step and the last point
- **`CarrMadanLewisMethod`** computes the sum of `LewisMethod` with a fast Fourier transform. **`CarrMadanMethod`** does the same for the integral of Carr and Madan

`CosMethod` needs the fewest evaluations of the model, which are most of the time of a price:

![Error against Black–Scholes by evaluations of the model, for three methods](assets/figures/convergence-light.svg)![Error against Black–Scholes by evaluations of the model, for three methods](assets/figures/convergence-dark.svg)

[Error control](error_control.md) derives every choice, with the proofs.

### Give the size yourself

You can also fix the size. Then the cost is always the same, and the error is not known:

- `CosMethod(2^12)`: the number of terms
- `LewisMethod(600.0, 20000)`: the last point and the number of points
- `CarrMadanLewisMethod(60.0, 10)` and `CarrMadanMethod(60.0, 10)`: the last point, and the power of two of the number of points

A size that is right for one model can be wrong for another, and for the same model with other parameters. So in a calibration prefer a tolerance.

## Control variate

[`ControlVariate`](@ref)`(method)` computes only the difference from Black–Scholes, and adds the formula. The difference is smaller and smoother, so `LewisMethod` and the two Carr–Madan methods need fewer points:

```@example methods
pricer(heston, und, rate, ControlVariate(LewisMethod(1e-6)), smile)
```

- **Use it in a [plan](plans.md)**, where the points are chosen once, in models for which `CosMethod` needs many terms: Heston, or Variance Gamma with a short maturity
- **Do not use it for one price**: choosing the points costs more than they save
- **Do not use it around `CosMethod`**: it gains nothing ([why](error_control.md#Difference-with-a-reference-model))

## Calls and puts

Each method computes one of the two, and gets the other from the put–call parity. So they have the same accuracy, and a smile can mix them at no cost.
