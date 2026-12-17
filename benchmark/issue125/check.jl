# Gradient check of the dual-number rule (#125) against ForwardDiff: the exponent alone, then the 9 x 12 losses.
using FinancialFFT, FinancialMonteCarlo, ForwardDiff, Zygote, Mooncake, Enzyme, Printf, Random
relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
Random.seed!(1)
if get(ENV, "SKIP_EXPONENT", "") == ""
    # 1. the exponent alone: L = Σ real(conj(w) ψ(v; θ, T)), gradient in θ, T and the nodes (real and imaginary parts)
    for (name, mk, x0) in (("Heston", x -> HestonProcess(x[1], x[2], x[3], x[4], x[5], x[6]), [0.3, 0.2, 0.05, 1.5, -0.7, 0.04]), ("VG", x -> VarianceGammaProcess(x[1], x[2], x[3]), [0.2, -0.1, 0.2]))
        n = 200
        w = randn(ComplexF64, n)
        P = length(x0)
        for (vname, v0) in (("Lewis nodes", complex.(0.5, range(0.0, 60.0, length = n))), ("COS nodes", complex.(0.0, range(0.0, 60.0, length = n))))
            z0 = [x0; 0.7; real.(v0); imag.(v0)]
            L(z) = sum(real.(conj.(w) .* FinancialFFT.characteristic_exponent_vi(complex.(z[(P+2):(P+1+n)], z[(P+2+n):end]), mk(z[1:P]), z[P+1])))
            g_fd = ForwardDiff.gradient(L, z0)
            g_zy = Zygote.gradient(L, z0)[1]
            cache = Mooncake.prepare_gradient_cache(L, z0)
            g_mc = Mooncake.value_and_gradient!!(cache, L, z0)[2][2]
            @printf("EXPONENT | %s %s | Zygote %.2e | Mooncake %.2e\n", name, vname, relerr(g_zy, g_fd), relerr(g_mc, g_fd))
        end
    end
end
# 2. the losses of benchmark/lanes.jl
Ks = collect(range(7000.0, 13000.0, length = 12))
const sms = [FinancialMonteCarlo.EuropeanOptionSmile(T, Ks, Ks .>= 10000) for T in (0.07, 0.15, 0.32, 0.57, 0.82, 1.07, 1.57, 2.32, 3.32)]
loss(model, und, method, sms) = sum(sum(pricer(model, und, ZeroRate(zero(und.S0)), method, s)) for s in sms)
models = (("Heston", x -> HestonProcess(x[1], x[2], 0.0, x[3], x[4], x[5]), [0.3, 0.2, 1.5, -0.7, 0.04]), ("VG", x -> VarianceGammaProcess(x[1], x[2], x[3]), [0.2, -0.1, 0.2]))
for (name, mk, x) in models, (mn, method) in (("Lewis", LewisMethod(100.0, 4001)), ("Cos", CosMethod(1024)))
    f = x -> loss(mk(x), Underlying(10000.0, 0.01), method, sms)
    g_fd = ForwardDiff.gradient(f, x)
    g_zy = Zygote.gradient(f, x)[1]
    cache = Mooncake.prepare_gradient_cache(f, x)
    g_mc = Mooncake.value_and_gradient!!(cache, f, x)[2][2]
    g_en = Enzyme.gradient(Enzyme.Reverse, Const(f), x)[1]
    @printf("LOSS | %s %s | Zygote %.2e | Mooncake %.2e | Enzyme reverse %.2e\n", name, mn, relerr(g_zy, g_fd), relerr(g_mc, g_fd), relerr(g_en, g_fd))
end
