# Get the density

`density` gives the probability density of the log-return ``\log(S_T / S_0)`` as a function. You need it to weight simulated paths, as the [likelihood ratio method](https://rcalxrc08.github.io/VibratoMonteCarlo.jl/lrm/) does, or to look at what a model says about the tails.

```@example densities
using FinancialFFT, FinancialMonteCarlo

und, rate, T = Underlying(100.0, 0.01), ZeroRate(0.02), 1.0
model = HestonProcess(0.6, 0.2, 0.0, 1.5, -0.7, 0.04)
f = density(model, und, rate, FFTDensityInverter(), T)
f(-0.2), f(0.0), f(0.2)
```

The density does not depend on the spot. It is zero outside the interval from `f.a` to `f.b`, which the package chooses so that almost nothing is left out.

![Density of the log-return of three models, with a logarithmic scale](assets/figures/densities-light.svg)![Density of the log-return of three models, with a logarithmic scale](assets/figures/densities-dark.svg)

The scale is logarithmic, so you see the tails. In Black–Scholes they fall as a parabola. In the other models large losses are much more probable.

## Choose how to compute it

- **Many points, such as one for each path**: `FFTDensityInverter()`. After one Fourier transform a point costs about 30 ns
- **A few points of a smooth density**: `CosDensityMethod()`. It is more accurate there, and a point costs about 300 ns
- **A density with a peak**, as Variance Gamma with a short maturity: `FFTDensityInverter(16)`. `CosDensityMethod` is wrong by some percent at the peak

For many points use `density_values`, which also works with a `CuArray`:

```@example densities
FinancialFFT.density_values(f, [-0.2, 0.0, 0.2])
```

Both methods take sizes and not a tolerance. Their errors are absolute: **far in the tails, where the density is below about `1e-12`, its value has no correct digits**, and neither has its logarithm.

They can also price an option, as in `pricer(model, und, rate, FFTDensityInverter(), option)`, but `CosMethod` is faster and more accurate for that.

## Differentiate the density

The derivative of the logarithm of the density in a parameter is its *score*, the weight of the likelihood ratio method:

```@example densities
using ForwardDiff
merton(σ) = MertonProcess(σ, 0.5, -0.1, 0.15)
log_density(σ, y) = log(density(merton(σ), und, rate, FFTDensityInverter(), T)(y))
ForwardDiff.derivative(σ -> log_density(σ, 0.1), 0.2)
```

[VibratoMonteCarlo.jl](https://rcalxrc08.github.io/VibratoMonteCarlo.jl/) uses these scores for Greeks by simulation.
