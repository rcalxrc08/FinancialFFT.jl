```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide</span> Every Greek from one code path</p>
```

# Automatic differentiation

Prices are generic functions of the inputs of the model, the curve, and the payoff, so they can be differentiated by the
following back-ends, loaded with the corresponding package:

```@raw html
</div>
```

| Method | DualNumbers | HyperDualNumbers | TaylorSeries | ForwardDiff | ReverseDiff | Zygote | Mooncake | Enzyme |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| `LewisMethod` | yes | yes | yes | yes | yes | yes | yes | yes |
| `CosMethod` | yes | yes | yes | yes | yes | yes | yes | yes |
| `CarrMadanLewisMethod` | yes | yes | yes | yes | yes | yes | yes | yes |
| `CarrMadanMethod` | yes | yes | yes | yes | yes | yes | yes | yes |
| `ControlVariate` | yes | yes | yes | yes | yes | yes | yes | yes |
| `FFTDensityInverter` | yes | yes | yes | yes | yes | yes | yes | yes |
| `CosDensityMethod` | yes | yes | yes | yes | yes | yes | yes | yes |

The test suite checks each entry against the closed formulas of Black and Scholes, for European and binary options and
their smiles, with all of the inputs `S0`, `K`, `r`, `T`, `σ`, `d`. Gradients can be taken through the Heston model too.
TaylorSeries covers both `Taylor1` and `TaylorN`, which gives the mixed derivatives of several inputs at once:

```@example ad
using FinancialFFT, FinancialMonteCarlo, ForwardDiff

method, option = LewisMethod(600.0, 20000), EuropeanOption(1.0, 100.0)
price(x) = pricer(BlackScholesProcess(x[3]), Underlying(x[1], x[4]), ZeroRate(x[2]), method, option)
ForwardDiff.gradient(price, [100.0, 0.02, 0.2, 0.01])
```

`TaylorN` works in the same way; its variables are declared with `variables!`, or `set_variables` before TaylorSeries 0.23:

```julia
using TaylorSeries

δS, δσ = TaylorSeries.variables!("δS δσ"; order = 2)
pricer(BlackScholesProcess(0.2 + δσ), Underlying(100.0 + δS, 0.01), ZeroRate(0.02), method, option)
```

Densities are differentiated in the same way, through `log(f(y))` (see [Densities](methods.md#Densities)):

| Density | DualNumbers | HyperDualNumbers | TaylorSeries | ForwardDiff | ReverseDiff | Zygote | Mooncake | Enzyme |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| `FFTDensityInverter` | yes | yes | yes | yes | yes | yes | yes | yes |
| `CosDensityMethod` | yes | yes | yes | yes | yes | yes | yes | yes |

## Choosing a back-end

All the back-ends give the same derivatives, at very different costs. A forward-mode back-end (DualNumbers,
HyperDualNumbers, TaylorSeries, ForwardDiff) carries the derivatives along with the values through the characteristic
function, the sums and the FFTs: its cost grows with the number of inputs and does not depend on the number of
outputs. A reverse-mode back-end (ReverseDiff, Zygote, Mooncake) records or transforms the pricer and runs it
backwards: its cost does not depend on the number of inputs, but each output needs its own backward pass. The tables
give the time of each derivative as a multiple of the time of the price it differentiates (of one smile for the tasks
on smiles), measured with [`benchmark/ad.jl`](https://github.com/rcalxrc08/FinancialFFT.jl/blob/master/benchmark/ad.jl)
and [`benchmark/ad_gpu.jl`](https://github.com/rcalxrc08/FinancialFFT.jl/blob/master/benchmark/ad_gpu.jl) on an Intel
Core i7-8550U and an NVIDIA GeForce MX150 (Julia 1.13); the ratios carry over to other machines better than the times.
The CPU tables are of version 0.11.14, whose prices are up to three times faster than before: a ratio can be higher than in an older
version for a derivative that takes less time.
`TaylorN` has one variable per input and order 1, order 2 for the Hessian. A number of order ``k`` in ``n`` variables has
``\binom{n + k}{k}`` coefficients, 8 at order 1 and 36 at order 2 with seven inputs, so its cost grows fast with the order.

The gradient of a Black–Scholes price in its three inputs ``(S_0, r, \sigma)``, for every method:

| Method | price | DualNumbers | HyperDualNumbers | TaylorN | ForwardDiff | ReverseDiff | ReverseDiff, compiled tape | Zygote | Mooncake | Enzyme, forward | Enzyme, reverse |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `LewisMethod(600, 20000)` | 132 μs | 10 | 12 | 350 | **1.9** | 590 | 82 | 6.1 | 11 | 4.8 | 5.9 |
| `CosMethod(2^12)` | 72 μs | 16 | 18 | 510 | **2.6** | 1100 | 98 | 6.8 | 14 | 7.2 | 5.6 |
| `CarrMadanLewisMethod(400, 12)` | 300 μs | 5.7 | 10 | 77 | 3.2 | 93 | 15 | 3.8 | 3.6 | 3.1 | **2.6** |
| `CarrMadanMethod(400, 12)` | 324 μs | 5.5 | 10.0 | 120 | 3.5 | 98 | 16 | 4.0 | 3.7 | 3.4 | **2.6** |
| `CosDensityMethod()` | 97 μs | 3.2 | 3.1 | 12 | **1.0** | 15 | 1.3 | 1.4 | 1.6 | 1.8 | 1.7 |
| `FFTDensityInverter()` | 359 μs | 5.6 | 11 | 200 | 4.1 | 140 | 20 | 4.1 | 6.9 | 4.2 | **3.4** |

Heston with `CosMethod(2^10)`, whose inputs are ``(S_0, r, \sigma, \sigma_0, \kappa, \rho, \theta)``, by task (one
price takes 69 μs, a smile of 101 strikes 125 μs):

| Task | DualNumbers | HyperDualNumbers | TaylorN | ForwardDiff | ReverseDiff | ReverseDiff, compiled tape | Zygote | Mooncake | Enzyme, forward | Enzyme, reverse |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| gradient of a price, 7 inputs | 42 | 67 | 240 | 5.9 | 1500 | 160 | **3.7** | 4.8 | 7.0 | 5.5 |
| gradient of the sum of a smile of 101 strikes, 7 inputs | 64 | 80 | 1700 | 7.6 | 4600 | 530 | 7.6 | 9.5 | 8.8 | **5.7** |
| Jacobian of a smile, 101 × 7 | 60 |  | 1300 | **7.5** | 53000 |  | 760 |  | 11 | 730 |
| gradient of the sum of a smile in its 101 strikes | 470 | 750 |  | 14 | 3800 | 400 | 7.5 | 9.5 | 500 | **5.5** |
| Hessian of a price, 7 × 7 |  | 270 | 470 | 53 | 29000 |  | **50**¹ |  |  |  |

¹ `Zygote.hessian` is forward over reverse: ForwardDiff through the reverse pass of Zygote.

On the GPU (`CudaMode`), in Float32: on consumer GPUs Float64 runs at a fraction of the rate of Float32 (1/32 on the
MX150), and Float32 gradients agree with the Float64 ones to a relative 1e-6 to 1e-4, enough for a calibration. The
gradient of the sum of a Heston smile of 101 strikes in its 7 inputs, the shape of a calibration loss, for every
method (in brackets the relative error against the Float64 gradient on the CPU):

| Method (GPU, Float32) | price | ForwardDiff | Zygote | Mooncake | Enzyme |
|:--|--:|--:|--:|--:|:--|
| `LewisMethod(400, 4001)` | 361 μs | **2.6** (3e-6) | 5.6 (1e-6) | 7.8 (2e-6) | fails |
| `CosMethod(2^10)` | 484 μs | **1.2** (5e-6) | 3.5 (6e-6) | 4.9 (1e-5) | fails |
| `CarrMadanLewisMethod(400, 12)` | 785 μs | **1.4** (6e-7) | 5.2 (2e-6) | 9.0 (3e-6) | fails |
| `CarrMadanMethod(400, 12)` | 821 μs | **1.4** (3e-7) | 5.0 (2e-7) | 8.8 (2e-7) | fails |
| `CosDensityMethod()` | 546 μs | **1.1** (7e-6) | 4.0 (4e-6) | 5.7 (8e-6) | fails |
| `FFTDensityInverter()` | 1.7 ms | **2.9** (8e-5) | 7.7 (7e-5) | 4.4 (7e-5) | fails |

and the Heston tasks with `CosMethod(2^10)` (a price takes 226 μs, a smile 462 μs, mostly in kernel launches):

| Task (GPU, Float32) | ForwardDiff | Zygote |
|:--|--:|--:|
| gradient of a price, 7 inputs | **1.1** | 6.2 |
| gradient of the sum of a smile of 101 strikes, 7 inputs | **1.2** | 3.8 |
| Jacobian of a smile, 101 × 7 | **1.2** | 320 |

Both tables are of 2026-12-26, except the column of Enzyme and the rows of the two Carr–Madan methods (2026-12-29). Every model and the COS smile have reverse rules for the whole formula
([#160](https://github.com/rcalxrc08/FinancialFFT.jl/issues/160), [#182](https://github.com/rcalxrc08/FinancialFFT.jl/issues/182)), so a Zygote gradient launches 30 kernels with `CosMethod`, whatever the model. Each row is measured in a process of its own, since on a small GPU the pressure on the memory pool of one case slows
what runs after it. `CosDensityMethod` prices with the Simpson sums in closed form
([#106](https://github.com/rcalxrc08/FinancialFFT.jl/issues/106)): its gradients take about 1 MB on the device, where
the node-by-node sum took 0.4 GB. In Float64 the MX150 gives ForwardDiff 3 to 8 prices on Lewis and COS,
at prices 1.1 to 2 times those in Float32 (`CosDensityMethod`: price 1.6 ms, ForwardDiff 1.3,
Zygote 4.3, Mooncake 3.5 prices).

The tables leave out the first call, which compiles the derivative. In a new session, the first gradient of a
`CosMethod` price takes, including the compilation of the price itself (4.1 s): DualNumbers 5.0 s, ForwardDiff 5.2 s,
HyperDualNumbers 6.3 s, ReverseDiff 9.3 s, TaylorN 25 s, Zygote 55 s, Mooncake 116 s (with the preparation of its
cache, which the tables leave out too), Enzyme 63 s in forward and 65 s in reverse mode (compilation times of 2026-12-04).

Which back-end to use:

- **Greeks, and a gradient in a few parameters** (a calibration loss, the scores of a density): ForwardDiff. It is the
  fastest or close with two or three inputs, at 1 to 4 prices, and compiles in about the time of the price.
  With the seven inputs of Heston it takes 6 to 8 prices, and the fastest reverse-mode back-end 4 to 6. Enzyme in reverse mode is the fastest on the
  Carr–Madan methods and on a smile, at the cost of a minute of compilation at the first call, and on the CPU only.
  On the GPU ForwardDiff is the fastest for every method, at 1.1 to 5 prices
  in Float32, since the dual numbers ride in the kernels of the price; use Float32 there.
- **A Jacobian with more outputs than inputs** (a smile in the parameters of the model, the step of a
  Levenberg–Marquardt calibration, as in [FinancialCalibrator.jl](https://rcalxrc08.github.io/FinancialCalibrator.jl/calibration/)): ForwardDiff, which gets every output in one
  pass. A reverse-mode back-end needs one backward pass per strike.
- **A gradient in many inputs** (every strike of a smile, the points of a curve): Enzyme in reverse mode, whose
  backward pass costs about 3 to 6 times the function whatever the number of inputs (5.5 smiles for the 101 strikes),
  then Zygote (7.5) and Mooncake (9.5); ForwardDiff, which carries the inputs in chunks, takes 14 smiles with 101 of
  them, and falls further behind as they grow. Zygote and Mooncake also run on the GPU, Enzyme not yet. The three
  compile for about a minute or two at the first call, which pays off over many gradients only.
- **Second derivatives:** `ForwardDiff.hessian`, or `Zygote.hessian` (forward over reverse) when the inputs are many.
  For one second derivative only (a gamma, one cross Greek), HyperDualNumbers in one pass of the pair of directions.
- **One directional derivative** (one Greek, a derivative along a direction): DualNumbers, one pass of a single dual
  number, cheaper than a full gradient.
- **Derivatives of high order:** TaylorSeries, `Taylor1` for one input to any order, `TaylorN` for all the mixed
  derivatives of several inputs in one pass. Its numbers are heap-allocated polynomials, so for first and
  second derivatives it is 10 to 200 times slower than ForwardDiff: use it for the orders the others do not reach. Why a
  `Taylor1` through `LewisMethod` gives every order of any parameter, and the identities it satisfies:
  [The Dual Spectral Theorem](spectral.md).
- **ReverseDiff** is the slowest: every operation on a tracked number is recorded on a tape at each call. A compiled
  tape is 6 to 12 times faster, but it replays the operations recorded at one point, with every quantity that the
  package keeps constant for differentiation frozen at that point: the optima of the COS range, the range of the densities,
  and the grid of the Carr-Madan methods chosen from a tolerance. Reuse a compiled tape only near the point where it
  was recorded.

## Known limitations

- ReverseDiff.jl requires version 1.18 or later.
- On the GPU ForwardDiff.jl, Zygote.jl and Mooncake.jl (0.5.74 and later) differentiate every method, see [GPU](@ref)
  ([#63](https://github.com/rcalxrc08/FinancialFFT.jl/issues/63)).
- Enzyme.jl differentiates every method and density on the CPU, in forward and reverse mode, through an extension
  on EnzymeCore that marks the constants of the methods inactive and gives the rules of the FFTs
  ([#62](https://github.com/rcalxrc08/FinancialFFT.jl/issues/62)). Pass the function to differentiate as `Const(f)`,
  with its inputs indexed, not splatted (`x -> f(x...)` makes Enzyme look for a shadow of `f`). On the GPU it does
  not work yet: with Enzyme 0.13.221 and CUDA.jl 6.5.1 both modes stop on every method at an assertion of Enzyme
  (`num_inline_roots == inline_roots_type(arg.typ)`,
  [Enzyme.jl#4094](https://github.com/EnzymeAD/Enzyme.jl/issues/4094)); behind it, reverse mode fails on broadcasts
  over `CuArray`s ([Enzyme.jl#3451](https://github.com/EnzymeAD/Enzyme.jl/issues/3451)), and forward mode needed
  runtime activity even with constant arrays ([Enzyme.jl#4017](https://github.com/EnzymeAD/Enzyme.jl/issues/4017))
  and had no derivative of the CUDA `sincos` intrinsic of the complex exponential, which every method uses
  ([Enzyme#2552](https://github.com/EnzymeAD/Enzyme/issues/2552),
  [Enzyme#3307](https://github.com/EnzymeAD/Enzyme/issues/3307)).
