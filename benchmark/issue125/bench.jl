# #125: gradients of the 9 x 12 Lewis and COS losses of benchmark/lanes.jl, one fresh process per run.
# Usage: julia --project=benchmark bench.jl <label>; prints BENCH | label | case | back-end | min ms | MiB
using FinancialFFT, FinancialMonteCarlo, BenchmarkTools, ForwardDiff, Zygote, Mooncake, Enzyme, Printf
const label = get(ARGS, 1, "?")
Ks = collect(range(7000.0, 13000.0, length = 12))
const sms = [FinancialMonteCarlo.EuropeanOptionSmile(T, Ks, Ks .>= 10000) for T in (0.07, 0.15, 0.32, 0.57, 0.82, 1.07, 1.57, 2.32, 3.32)]
loss(model, und, method, sms) = sum(sum(pricer(model, und, ZeroRate(zero(und.S0)), method, s)) for s in sms)
report(case, be, b) = @printf("BENCH | %s | %s | %s | %.3f | %.2f\n", label, case, be, 1e3 * minimum(b).time / 1e9, b.memory / 2^20)
for (name, mk, x) in (("Heston", x -> HestonProcess(x[1], x[2], 0.0, x[3], x[4], x[5]), [0.3, 0.2, 1.5, -0.7, 0.04]), ("VG", x -> VarianceGammaProcess(x[1], x[2], x[3]), [0.2, -0.1, 0.2])), (mn, method) in (("Lewis", LewisMethod(100.0, 4001)), ("Cos", CosMethod(1024)))
    f = x -> loss(mk(x), Underlying(10000.0, 0.01), method, sms)
    case = "$name $mn"
    report(case, "price", @benchmark($f($x), seconds = 3))
    report(case, "ForwardDiff", @benchmark(ForwardDiff.gradient($f, $x), seconds = 3))
    report(case, "Zygote", @benchmark(Zygote.gradient($f, $x), seconds = 3))
    cache = Mooncake.prepare_gradient_cache(f, x)
    report(case, "Mooncake", @benchmark(Mooncake.value_and_gradient!!($cache, $f, $x), seconds = 3))
    report(case, "Enzyme reverse", @benchmark(Enzyme.gradient(Enzyme.Reverse, Const($f), $x), seconds = 3))
end
