# Choose a differentiation package

Use ForwardDiff. It is the fastest for two or three Greeks, close to it for the gradient in the parameters of a model, and it starts in seconds.

- **Greeks, and a gradient in up to ten inputs or so**: ForwardDiff
- **Every price of a smile, in the parameters**: ForwardDiff, in one pass. The others need one pass for each strike
- **A gradient in many inputs**, such as the strikes or the points of a curve, **or thousands of gradients in one session**: Enzyme or Zygote
- **Second derivatives**: `ForwardDiff.hessian`, or `Zygote.hessian` with many inputs. For one of them, such as a gamma, HyperDualNumbers
- **Derivatives of any order**: TaylorSeries with [`LewisMethod`](spectral.md)
- **On a GPU**: ForwardDiff, then Zygote or Mooncake

Every method, density and contract of this package works with all of them, and with DualNumbers and ReverseDiff too.

```@example ad
using FinancialFFT, FinancialMonteCarlo, FinancialToolbox, ForwardDiff

method = CosMethod(1e-6; gradient_tolerance = 1e-6)
option = BinaryEuropeanOption(1.0, 105.0)
function price(x)
    S, r, σ = x
    return pricer(BlackScholesProcess(σ), Underlying(S, 0.01), ZeroRate(r), method, option)
end
formula(x) = blsbin(x[1], 105.0, x[2], 1.0, x[3], 0.01)
inputs = [100.0, 0.02, 0.2]   # spot, rate, volatility
[ForwardDiff.gradient(price, inputs) ForwardDiff.gradient(formula, inputs)]
```

The option pays 1, where the derivatives of a simulation are wrong. Here they agree with the formula.

## When are the derivatives wrong?

- **With a tolerance alone, they err more than the price.** In tests the error was up to 55 times the tolerance. Use [`gradient_tolerance`](methods.md#Accuracy-of-the-derivatives), or a smaller tolerance
- **Second derivatives err more again.** Compare them once with a tolerance a hundred times smaller
- **In Variance Gamma with a short maturity** some derivatives are not finite, or cannot be computed in this way. `gradient_tolerance` throws an error there, and a fixed size gives a wrong number
- **With a compiled tape of ReverseDiff**, the choices that the method made for the first inputs stay. Use the tape only near them

## Which is the fastest?

The chart says how many times longer a gradient takes than the price itself, for Heston with `CosMethod`. On the left the inputs are the spot, the rate and five parameters of one price, and on the right the 101 strikes of a smile:

![Time of a gradient in prices, with 7 inputs and with 101 inputs, for four packages](assets/figures/gradients-light.svg)![Time of a gradient in prices, with 7 inputs and with 101 inputs, for four packages](assets/figures/gradients-dark.svg)

```@example ad
Main.DocumentationFigures.measured_note()  # hide
```

The first gradient of a session also compiles. That takes about 5 seconds with ForwardDiff, and one to two minutes with Zygote, Mooncake and Enzyme. So with seven inputs Zygote is faster for each gradient, but ForwardDiff is the better choice unless you need very many. ReverseDiff compiles fast, but a gradient here takes more than a hundred prices, also with a compiled tape.

## Code for the other packages

Each needs its own package, loaded with `using`. They take the function `price` above, which is real valued, with a vector:

```julia
using Zygote
Zygote.gradient(price, inputs)[1]

using Mooncake
cache = Mooncake.prepare_gradient_cache(price, inputs)
value, (_, gradient) = Mooncake.value_and_gradient!!(cache, price, inputs)

using Enzyme
Enzyme.gradient(Enzyme.Reverse, Const(price), inputs)[1]
```

With Enzyme write the function with a vector and its indices, as here. `x -> f(x...)` fails. Enzyme does not work on a GPU, and neither does ReverseDiff.

For mixed derivatives of several inputs in one pass use `TaylorN`:

```julia
using TaylorSeries
δS, δσ = TaylorSeries.variables!("δS δσ"; order = 2)
pricer(BlackScholesProcess(0.2 + δσ), Underlying(100.0 + δS, 0.01), ZeroRate(0.02), method, option)
```

Each coefficient is a derivative divided by the factorials of its orders. Before version 0.23 of TaylorSeries the function is `set_variables`.
