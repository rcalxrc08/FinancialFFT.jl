# The lane count of the Clenshaw sums of CPU smiles (#120): losses of 9 maturities × 12 strikes at a given number of
# lanes, one fresh process per count. Usage: julia --project=benchmark benchmark/lanes.jl <lanes | default>
# Prints one line per case: LANES | <lanes> | <case> | <minimum time>. The workflow Lanes.yml runs it on several CPUs.
using FinancialFFT, FinancialMonteCarlo, BenchmarkTools, ForwardDiff, Mooncake, Printf
const arg = get(ARGS, 1, "default")
arg == "default" || @eval FinancialFFT clenshaw_lanes(::Type{T}) where {T} = $(parse(Int, arg))
arg == "default" || @eval FinancialFFT clenshaw_cos_lanes(::Type{T}) where {T} = $(parse(Int, arg))
println("CPU | ", Sys.CPU_NAME, " | ", Sys.ARCH, " | lanes ", FinancialFFT.clenshaw_lanes(Float64), ", density lanes ", FinancialFFT.clenshaw_cos_lanes(Float64))
function smiles(FT)
    Ks = collect(range(FT(7000), FT(13000), length = 12))
    return [FinancialMonteCarlo.EuropeanOptionSmile(FT(T), Ks, Ks .>= 10000) for T in (0.07, 0.15, 0.32, 0.57, 0.82, 1.07, 1.57, 2.32, 3.32)]
end
loss(model, und, method, sms) = sum(sum(pricer(model, und, ZeroRate(zero(und.S0)), method, s)) for s in sms)
for FT in (Float64, Float32)
    sms = smiles(FT)
    und = Underlying(FT(10000), FT(0.01))
    for (name, model) in (("VG", VarianceGammaProcess(FT(0.2), FT(-0.1), FT(0.2))), ("Heston", HestonProcess(FT(0.3), FT(0.2), FT(0), FT(1.5), FT(-0.7), FT(0.04)))), (mn, method) in (("Lewis", LewisMethod(FT(100), 4001)), ("Cos", CosMethod(1024)))
        t = @belapsed loss($model, $und, $method, $sms) seconds = 3
        @printf("LANES | %s | %s %s %s price | %.3f ms\n", arg, name, mn, FT, 1e3 * t)
    end
end
# CosDensity at many points (#123): the real series, one chain per point
for FT in (Float64, Float32), n in (101, 1001)
    dens = density(HestonProcess(FT(0.3), FT(0.2), FT(0), FT(1.5), FT(-0.7), FT(0.04)), Underlying(FT(100), FT(0.01)), ZeroRate(FT(0.02)), CosDensityMethod(), FT(1))
    y = collect(range(FT(-1), FT(1), length = n))
    @printf("LANES | %s | CosDensity %d points %s | %.4f ms\n", arg, n, FT, 1e3 * (@belapsed FinancialFFT.density_values($dens, $y) seconds = 2))
end
sms = smiles(Float64)
f = x -> loss(HestonProcess(x[1], x[2], 0.0, x[3], x[4], x[5]), Underlying(10000.0, 0.01), LewisMethod(100.0, 4001), sms)
x = [0.3, 0.2, 1.5, -0.7, 0.04]
cache = Mooncake.prepare_gradient_cache(f, x)
@printf("LANES | %s | Heston Lewis Float64 ForwardDiff | %.3f ms\n", arg, 1e3 * (@belapsed ForwardDiff.gradient($f, $x) seconds = 3))
@printf("LANES | %s | Heston Lewis Float64 Mooncake | %.3f ms\n", arg, 1e3 * (@belapsed Mooncake.value_and_gradient!!($cache, $f, $x) seconds = 3))
