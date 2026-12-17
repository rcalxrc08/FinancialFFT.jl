using FinancialFFT, FinancialMonteCarlo, ForwardDiff, Zygote, Mooncake
const HITS = Ref(0)
ext = Base.get_extension(FinancialFFT, :FinancialFFTForwardDiffExt)
orig = which(FinancialFFT.exponent_dual_pullback, Tuple{Vector{Complex{ForwardDiff.Dual{ext.ExponentTag, Float64, 8}}}, Vector{ComplexF64}})
@eval ext function FinancialFFT.exponent_dual_pullback(Dψ::AbstractArray{<:Complex{<:ForwardDiff.Dual{Tg, FT, N}}}, ȳ) where {Tg, FT, N}
    Main.HITS[] += 1
    total = sum(Broadcast.instantiate(Broadcast.broadcasted(exponent_contribution, Dψ, ȳ)))
    p̄ = ForwardDiff.partials(total).values
    return ntuple(k -> p̄[k], Val(N - 2)), p̄[N-1]
end
Ks = collect(range(7000.0, 13000.0, length = 12))
sm = FinancialMonteCarlo.EuropeanOptionSmile(0.5, Ks, Ks .>= 10000)
for (name, mk, x) in (("Heston", x -> HestonProcess(x[1], x[2], 0.0, x[3], x[4], x[5]), [0.3, 0.2, 1.5, -0.7, 0.04]), ("VG", x -> VarianceGammaProcess(x[1], x[2], x[3]), [0.2, -0.1, 0.2])), (mn, meth) in (("Lewis", LewisMethod(100.0, 4001)), ("Cos", CosMethod(1024)))
    f = x -> sum(pricer(mk(x), Underlying(10000.0, 0.01), ZeroRate(0.0), meth, sm))
    HITS[] = 0
    Zygote.gradient(f, x)
    z = HITS[]
    HITS[] = 0
    c = Mooncake.prepare_gradient_cache(f, x)
    HITS[] = 0
    Mooncake.value_and_gradient!!(c, f, x)
    println("HIT | $name $mn | Zygote $z | Mooncake $(HITS[])")
end
