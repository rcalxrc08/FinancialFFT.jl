# GPU and execution modes

_What runs on the device and what each back-end cannot do there._ (Layer 3 reference.)

- `FinancialMonteCarlo.AbstractMode` (`SerialMode`, `MultiThreading`, `CudaMode`; `BaseMode` before 0.6) is the
  `mode` field of every method (`methods.md`, "Dispatch design").
- CUDA extension: `grid_sum` of a number on the device; the grids go to the device through `adapt_array`,
  which is `FinancialMonteCarlo.to_mode`, whose CUDA extension makes `CuArray`s keeping the element type.
- Kernels must not index arrays element-wise (the tests set `CUDA.allowscalar(false)`, the package does not). The rrule of `sum` of PatternVectors gives any
  vector a `PatternVector` cotangent, and ChainRules then computes `dot(Ȳ, B)` with a device `B`: PatternVectors does
  that `dot` with broadcasts (`autodiff.md`).
- Zygote cannot differentiate broadcasts whose intermediate results are tuples: pass real and imaginary parts as
  separate arrays (#42, closed: complex arrays were not faster overall on the CPU, and the GPU kept the split form).
- ReverseDiff cannot store tracked reals in GPU arrays.
- Mooncake's CUDA broadcast rules rejected arrays mixing real and complex element types and `mapreduce` other than `+`
  (chalk-lab/Mooncake.jl#1450, fixed upstream): with Mooncake 0.5.72 (2026-11-22, CUDA 6.5.1) Lewis, COS and
  `CosDensityMethod` differentiate on the GPU (22 Unexpected Passes, now tolerances of `mooncake_gpu` in `cases.jl`).
  The rest since #63 (2026-12-03, Mooncake 0.5.74): the Carr-Madan methods needed the `fft` rules for `CuArray`s (the
  rules are written on AbstractFFTs calls, the type was `Vector`; without them Mooncake differentiates cuFFT's plan
  creation, a `try`/`catch` it refuses) and the stencil of the sum at the strikes (`gridding_stencil`) as a zero-derivative primitive (Mooncake broadcasts
  `floor(Int, ·)` over its duals on the device); `FFTDensityInverter` calls the vectorised exponent instead of
  broadcasting `characteristic_exponent_i` with `Ref(model)` (a guard of Mooncake), has its stencils as primitives, and
  gathers a smile through a vector (a gather with a matrix of indices bitcasts on the device). Every `mooncake_gpu`
  entry of `cases.jl` has a tolerance.
- Enzyme does not work on the GPU: reverse mode on broadcasts over `CuArray`s (EnzymeAD/Enzyme.jl#3451), forward mode
  needs runtime activity (EnzymeAD/Enzyme.jl#4017) and has no derivative of the CUDA `__nv_sincos` of complex `exp`
  (EnzymeAD/Enzyme#2552, #3307). With CUDA < 6.5 forward mode is also silently wrong, primal included, after a
  host-to-device copy such as `adapt_array` (`convert(CuPtr, ::Managed)` loses the shadow, JuliaGPU/CUDA.jl#3332; found
  in rcalxrc08/FinancialMonteCarlo.jl#68, not tested here), and CUDA ≥ 6.4.2 needed LLVM.jl 10, which Enzyme did not
  allow (EnzymeAD/Enzyme.jl#3741; Enzyme 0.13.221 lifted the cap, then CUDA 6.5.1 hits EnzymeAD/Enzyme.jl#4094: on
  2026-12-04 both modes stop at its assertion on every method, Float32 and Float64, `benchmark/ad_gpu.jl` with
  `FFT_AD_ENZYME=1`).
- Best back-end on the GPU (2026-12-05, MX150, Float32, gradient of a smile in 7 inputs): ForwardDiff on every method
  (`CosDensityMethod` too since its closed form, #106), table in `docs/src/ad.md`. Use Float32 on consumer GPUs (Float64 at 1/32).
- Kernel launches dominate a price: 10-30 μs each on the MX150 whatever they compute, and a number read back to the host as
  much again. Count the broadcasts and the `sum`s to a number before adding one (#155: a few more made `CosMethod` 1.4-1.5
  times slower at 1024 terms), fuse what is per term or per strike into one broadcast, and leave a total on the device with
  `sum(…; dims = 1)`. In the terms × strikes broadcast the cost of an element counts too: a `sincos` and two `exp` in place
  of one `cos` were 2-4 times slower in Float64 and at 1001 strikes. Time both: 101 and 1001 strikes, 256 and 1024 terms.
- Mark `@inline` every function that a kernel calls on dual numbers: a call left in the kernel made the ForwardDiff kernels of terms × strikes 2-4 times slower, with
  the same operations (#160). On floats it makes no difference that was measured.
- Reductions (#160, device times on the MX150, 256 × 1001 to 4001 × 101): summing a lazy broadcast (`lazy_sums`) saves a kernel and the array of the terms, and is as fast or faster on floats;
  with 7 partials it is 1.1-2.9 times slower than the array and its `sum`, so dual numbers take the array. Two sums in one pass are a complex number, 1.1-6.5 times faster
  than a tuple. Arrays of tuples of dual numbers are slower to read than separate arrays.
- Count the launches of a gradient with `CUDA.@profile trace = true`: before #160 a Zygote gradient of a Heston smile launched 133 kernels for 0.4 ms of work, one for each step and each
  argument. A reverse rule for a whole formula, with several cotangents a pass, is what lowers them; faster kernels do not matter there.
- A lazy cotangent (`@thunk`) is free with Zygote only: Mooncake's `@from_rrule` evaluates it. Return `NoTangent()` for what is a constant.
- No product of three with an irrational in a broadcast (`a * invπ * x`): in Float32 Zygote does not compile it on the device. Multiply the numbers first.
- Do not guard a quotient by `u = 0` inside a device broadcast: take that term out of the sum, in closed form (`cos_first_term`,
  the indices start at 1). Two guards failed in #155: `iszero(u)` is false for a dual number of value zero (wrong Zygote and
  Mooncake gradients), an `ifelse` gives a NaN in Enzyme's reverse mode.
- The `gpu` suite runs METHOD_CASES (prices, ForwardDiff, Zygote) in `CudaMode`, with smile strikes as `CuArray`s, and
  compares other models and smiles with the CPU. GPU timings: `benchmark/ad_gpu.jl`.
- A kernel costs its launch, 10-30 μs, whatever it computes: put independent pieces of different lengths (the maturities of a surface) in one flat list, and find the
  piece of an element by a binary search in the kernel. A recurrence is serial: cut it in blocks that run in parallel (`surface_batch.jl`, D-043).
