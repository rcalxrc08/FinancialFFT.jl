# Use a GPU, or other number types

The GPU is a setting of the method, and the number type is that of your inputs.

## Is a GPU worth it?

- **One smile: no.** A GPU takes longer to start than a CPU to finish.
- **A large surface: yes**, above all for its derivatives. All the maturities are priced at once, so the time hardly grows with their number.
- **When the rest of your code is on the GPU already: yes**, the prices stay there.

A surface of 1920 quotes, 40 maturities, with Heston in `Float32`, on the CPU and on the small GPU of the same laptop:

| | CPU | GPU |
|:--|--:|--:|
| Prices, `CarrMadanMethod(1f-3)` | 0.68 ms | 0.23 ms |
| Gradient with Zygote, `CarrMadanMethod(1f-3)` | 7.2 ms | 1.0 ms |
| Prices, `CosMethod(1f-3)` | 0.38 ms | 0.46 ms |
| Gradient with Zygote, `CosMethod(1f-3)` | 3.0 ms | 2.1 ms |

## Move a method to the GPU

Load CUDA.jl and give the mode to the method:

```julia
using CUDA, FinancialFFT, FinancialMonteCarlo

method = CosMethod(1.0f-3; mode = CudaMode())
maturities = collect(0.1f0:0.1f0:3.0f0)
strikes = [collect(80.0f0:1.0f0:120.0f0) for _ in maturities]
surface = EuropeanOptionSurface(maturities, strikes, [K .>= 100 for K in strikes])
pricer(BlackScholesProcess(0.2f0), Underlying(100.0f0, 0.01f0), ZeroRate(0.02f0), method, surface)
```

- Every method works, and the prices of a smile or a surface stay on the GPU
- Give a surface, not one smile after the other. A `ControlVariate`, or a model of your own, is priced one maturity at a time
- Use `Float32`: most GPUs compute `Float64` many times slower
- `FinancialMonteCarlo.with_mode(method, CudaMode())` moves a method that you already have
- For derivatives use ForwardDiff, Zygote or Mooncake. Enzyme and ReverseDiff do not work on a GPU

## Use Float32 or BigFloat

The prices have the type of your numbers. `Float32` in gives `Float32` out:

```@example types
using FinancialFFT, FinancialMonteCarlo
option = EuropeanOption(1.0f0, 100.0f0)
pricer(BlackScholesProcess(0.2f0), Underlying(100.0f0, 0.01f0), ZeroRate(0.02f0), CosMethod(1.0f-3), option)
```

With `BigFloat` every number must be a `BigFloat`, and a smaller error needs more terms:

```@example types
setprecision(BigFloat, 128) do
    market = Underlying(big"100", big"0.01"), ZeroRate(big"0.02")
    pricer(BlackScholesProcess(big"0.2"), market..., CosMethod(2^10), EuropeanOption(big"1", big"100"))
end
```
