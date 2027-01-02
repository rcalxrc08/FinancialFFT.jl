# Use a GPU, or other number types

The GPU is a setting of the method, and the number type is that of your inputs.

## Is a GPU worth it?

For one smile, no: a smile of 101 strikes took 142 μs on the CPU of a laptop in `Float64`, and 444 μs on its GPU in `Float32`. A GPU is worth it with thousands of strikes, or when the rest of your code is there already.

Load CUDA.jl and give the mode to the method:

```julia
using CUDA, FinancialFFT, FinancialMonteCarlo

method = CosMethod(1.0f-3; mode = CudaMode())
smile = EuropeanOptionSmile(1.0f0, collect(80.0f0:0.01f0:120.0f0), fill(true, 4001))
pricer(BlackScholesProcess(0.2f0), Underlying(100.0f0, 0.01f0), ZeroRate(0.02f0), method, smile)
```

- Every method works, and the prices of a smile stay on the GPU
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
