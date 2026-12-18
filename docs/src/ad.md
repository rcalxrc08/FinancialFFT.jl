```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide 04</span> Every Greek from one code path</p>
```

# Automatic differentiation

Prices are generic functions of the inputs of the model, the curve, and the payoff, so they can be differentiated by the
following back-ends, loaded with the corresponding package:

```@raw html
<div class="fc-meta"><span>ForwardDiff</span><span>Zygote</span><span>Mooncake</span><span>Enzyme</span></div>
<nav class="fc-toc">
<a href="#Choosing-a-back-end"><b>01</b>Choosing a back-end</a>
<a href="#Known-limitations"><b>02</b>Known limitations</a>
</nav>
</div>
```

| Method | DualNumbers | HyperDualNumbers | TaylorSeries | ForwardDiff | ReverseDiff | Zygote | Mooncake | Enzyme |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| `LewisMethod` | yes | yes | yes | yes | yes | yes | yes | yes |
| `CosMethod` | yes | yes | yes | yes | yes | yes | yes | yes |
| `CarrMadanLewisMethod` | yes | yes | yes | yes | yes | yes | yes | yes |
| `CarrMadanMethod` | yes | yes | yes | yes | yes | yes | yes | yes |
| `FFTDensityInverter` | yes | yes | yes | yes | yes | yes | yes | yes |
| `CosDensityMethod` | yes | yes | yes | yes | yes | yes | yes | yes |

The test suite checks each entry against the closed formulas of Black and Scholes, for European and binary options and
their smiles, with all of the inputs `S0`, `K`, `r`, `T`, `σ`, `d`. Gradients can be taken through the Heston model too.
TaylorSeries covers both `Taylor1` and `TaylorN`, which gives the mixed derivatives of several inputs at once:

```@example ad
using FinancialFFT, FinancialMonteCarlo, ForwardDiff

price(x) = pricer(BlackScholesProcess(x[3]), Underlying(x[1], x[4]), ZeroRate(x[2]), LewisMethod(600.0, 20000), EuropeanOption(1.0, 100.0))
ForwardDiff.gradient(price, [100.0, 0.02, 0.2, 0.01])
```

`TaylorN` works in the same way; its variables are declared with `variables!`, or `set_variables` before TaylorSeries 0.23:

```julia
using TaylorSeries

δS, δσ = TaylorSeries.variables!("δS δσ"; order = 2)
pricer(BlackScholesProcess(0.2 + δσ), Underlying(100.0 + δS, 0.01), ZeroRate(0.02), LewisMethod(600.0, 20000), EuropeanOption(1.0, 100.0))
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

The gradient of a Black–Scholes price in its three inputs ``(S_0, r, \sigma)``, for every method:

| Method | price | DualNumbers | HyperDualNumbers | TaylorN | ForwardDiff | ReverseDiff | ReverseDiff, compiled tape | Zygote | Mooncake | Enzyme, forward | Enzyme, reverse |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `LewisMethod(600, 20000)` | 283 μs | 6.2 | 6.4 | 150 | **1.8** | 230 | 36 | 3.8 | 8.1 | 2.5 | 2.2 |
| `CosMethod(2^12)` | 351 μs | 3.2 | 4.0 | 41 | **1.3** | 47 | 6.0 | 6.2 | 6.9 | **1.3** | 1.8 |
| `CarrMadanLewisMethod(600, 16)` | 4.8 ms | 6.5 | 13 | 100 | 3.8 | 84 | 13 | 10 | 4.6 | 3.4 | **2.4** |
| `CarrMadanMethod(400, 18)` | 23 ms | 12 | 18 | 110 | 4.7 | 160 | 18 | 7.1 | 6.0 | 3.3 | **2.3** |
| `CosDensityMethod()` | 89 μs | 3.2 | 3.4 | 9.9 | **1.1** | 14 | 1.3 | 3.0 | 1.7 | 1.6 | 1.7 |
| `FFTDensityInverter()` | 364 μs | 5.7 | 10 | 140 | 3.6 | 130 | 15 | 4.9 | 8.8 | **2.7** | 3.2 |

Heston with `CosMethod(2^10)`, whose inputs are ``(S_0, r, \sigma, \sigma_0, \kappa, \rho, \theta)``, by task (one
price takes 251 μs, a smile of 101 strikes 502 μs):

| Task | DualNumbers | HyperDualNumbers | TaylorN | ForwardDiff | ReverseDiff | ReverseDiff, compiled tape | Zygote | Mooncake | Enzyme, forward | Enzyme, reverse |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| gradient of a price, 7 inputs | 17 | 22 | 54 | **2.9** | 290 | 42 | 7.6 | 7.2 | **2.9** | 3.5 |
| gradient of the sum of a smile of 101 strikes, 7 inputs | 15 | 27 | 230 | 3.9 | 1000 | 120 | 4.5 | 9.3 | 7.4 | **3.3** |
| Jacobian of a smile, 101 × 7 | 15 |  | 290 | **3.7** | 11000 |  | 390 |  | 7.6 | 380 |
| gradient of the sum of a smile in its 101 strikes | 160 | 220 |  | 32 | 770 | 91 | 4.7 | 8.9 | 120 | **2.3** |
| Hessian of a price, 7 × 7 |  | 85 | 110 | 32 | fails¹ |  | **23**² |  |  |  |

¹ `ReverseDiff.hessian` nests ReverseDiff in itself, and ReverseDiff has no arithmetic between nested tracked numbers.
² `Zygote.hessian` is forward over reverse: ForwardDiff through the reverse pass of Zygote.

On the GPU (`CudaMode`), in Float32: on consumer GPUs Float64 runs at a fraction of the rate of Float32 (1/32 on the
MX150), and Float32 gradients agree with the Float64 ones to a relative 1e-6 to 1e-4, enough for a calibration. The
gradient of the sum of a Heston smile of 101 strikes in its 7 inputs, the shape of a calibration loss, for every
method (in brackets the relative error against the Float64 gradient on the CPU):

| Method (GPU, Float32) | price | ForwardDiff | Zygote | Mooncake | Enzyme |
|:--|--:|--:|--:|--:|:--|
| `LewisMethod(400, 4001)` | 536 μs | **2.2** (3e-6) | 11 (1e-6) | 9.5 (4e-7) | fails |
| `CosMethod(2^10)` | 623 μs | **1.5** (4e-6) | 8.6 (2e-6) | 8.4 (5e-6) | fails |
| `CarrMadanLewisMethod(400, 14)` | 1.4 ms | **3.3** (3e-6) | 6.9 (3e-6) | 8.2 (3e-6) | fails |
| `CarrMadanMethod(400, 16)` | 1.9 ms | **7.9** (9e-6) | 8.7 (9e-6) | 18 (7e-6) | fails |
| `CosDensityMethod()` | 742 μs | **1.4** (7e-6) | 8.0 (4e-6) | 7.2 (8e-6) | fails |
| `FFTDensityInverter()` | 2.0 ms | **2.9** (8e-5) | 9.2 (7e-5) | 6.6 (7e-5) | fails |

and the Heston tasks with `CosMethod(2^10)` (a price takes 388 μs, a smile 532 μs, mostly in kernel launches):

| Task (GPU, Float32) | ForwardDiff | Zygote |
|:--|--:|--:|
| gradient of a price, 7 inputs | **1.5** | 11 |
| gradient of the sum of a smile of 101 strikes, 7 inputs | **1.8** | 11 |
| Jacobian of a smile, 101 × 7 | **1.8** | 760 |

Each row is measured in a process of its own, since on a small GPU the pressure on the memory pool of one case slows
what runs after it. `CosDensityMethod` prices with the Simpson sums in closed form
([#106](https://github.com/rcalxrc08/FinancialFFT.jl/issues/106)): its gradients take about 1 MB on the device, where
the node-by-node sum took 0.4 GB. In Float64 the MX150 gives ForwardDiff 3 to 8 prices on Lewis, COS and the
Carr–Madan methods, at prices 1.1 to 2 times those in Float32 (`CosDensityMethod`: price 1.6 ms, ForwardDiff 1.3,
Zygote 4.3, Mooncake 3.5 prices).

The tables leave out the first call, which compiles the derivative. In a new session, the first gradient of a
`CosMethod` price takes, including the compilation of the price itself (4.1 s): DualNumbers 5.0 s, ForwardDiff 5.2 s,
HyperDualNumbers 6.3 s, ReverseDiff 9.3 s, TaylorN 25 s, Zygote 55 s, Mooncake 116 s (with the preparation of its
cache, which the tables leave out too), Enzyme 63 s in forward and 65 s in reverse mode (compilation times measured
before the CPU tables, which are of 2026-12-04).

Which back-end to use:

- **Greeks, and a gradient in a few parameters** (a calibration loss, the scores of a density): ForwardDiff. It is the
  fastest or close in every row with a few inputs, at 1.1 to 5 prices, and compiles in about the time of the price.
  Enzyme is as fast or faster on the costlier methods and on smiles (1.3 to 3.5 prices, reverse mode first on the
  Carr–Madan methods and on a smile), at the cost of a minute of compilation at the first call, and on the CPU only.
  On the GPU ForwardDiff is the fastest for every method, at 1.4 to 8 prices
  in Float32, since the dual numbers ride in the kernels of the price; use Float32 there.
- **A Jacobian with more outputs than inputs** (a smile in the parameters of the model, the step of a
  Levenberg–Marquardt calibration, see [Calibration](calibration.md)): ForwardDiff, which gets every output in one
  pass. A reverse-mode back-end needs one backward pass per strike.
- **A gradient in many inputs** (every strike of a smile, the points of a curve): Enzyme in reverse mode, whose
  backward pass costs about 2 to 4 times the function whatever the number of inputs (2.3 smiles for the 101 strikes),
  then Zygote (4.7) and Mooncake (8.9); ForwardDiff, which carries the inputs in chunks, takes 32 smiles with 101 of
  them, and falls further behind as they grow. Zygote and Mooncake also run on the GPU, Enzyme not yet. The three
  compile for about a minute or two at the first call, which pays off over many gradients only.
- **Second derivatives:** `ForwardDiff.hessian`, or `Zygote.hessian` (forward over reverse) when the inputs are many.
  For one second derivative only (a gamma, one cross Greek), HyperDualNumbers in one pass of the pair of directions.
- **One directional derivative** (one Greek, a derivative along a direction): DualNumbers, one pass of a single dual
  number, cheaper than a full gradient.
- **Derivatives of high order:** TaylorSeries, `Taylor1` for one input to any order, `TaylorN` for all the mixed
  derivatives of several inputs in one pass. Its numbers are heap-allocated polynomials, so for first and
  second derivatives it is tens of times slower than ForwardDiff: use it for the orders the others do not reach. Why a
  `Taylor1` through `LewisMethod` gives every order of any parameter, and the identities it satisfies:
  [The Dual Spectral Theorem](spectral.md).
- **ReverseDiff** is the slowest: every operation on a tracked number is recorded on a tape at each call. A compiled
  tape is 6 to 10 times faster, but it replays the operations recorded at one point, with every quantity that the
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
  with its inputs indexed, not splatted (`x -> f(x...)` makes Enzyme look for a shadow of `f`). On Julia 1.10 (the
  LTS) `CosDensityMethod` fails with Enzyme: that version does not infer the type of the coefficients of the density,
  and Enzyme stops at the dynamic call ([#137](https://github.com/rcalxrc08/FinancialFFT.jl/issues/137)); from Julia
  1.11 it works. In forward mode on 1.10, Enzyme also needs `set_runtime_activity`. On the GPU it does
  not work yet: with Enzyme 0.13.221 and CUDA.jl 6.5.1 both modes stop on every method at an assertion of Enzyme
  (`num_inline_roots == inline_roots_type(arg.typ)`,
  [Enzyme.jl#4094](https://github.com/EnzymeAD/Enzyme.jl/issues/4094)); behind it, reverse mode fails on broadcasts
  over `CuArray`s ([Enzyme.jl#3451](https://github.com/EnzymeAD/Enzyme.jl/issues/3451)), and forward mode needed
  runtime activity even with constant arrays ([Enzyme.jl#4017](https://github.com/EnzymeAD/Enzyme.jl/issues/4017))
  and had no derivative of the CUDA `sincos` intrinsic of the complex exponential, which every method uses
  ([Enzyme#2552](https://github.com/EnzymeAD/Enzyme/issues/2552),
  [Enzyme#3307](https://github.com/EnzymeAD/Enzyme/issues/3307)).
