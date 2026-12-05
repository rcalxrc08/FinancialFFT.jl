# Timings of the AD back-ends on the GPU, as multiples of one price, for the GPU tables of docs/src/ad.md (issues #61,
# #63). Needs a CUDA GPU and CUDA.jl in the environment (not a dependency of the benchmark project, since CI has no GPU:
# add it to a copy), so it is not run by CI:
#     julia --project=<a copy of benchmark with CUDA> benchmark/ad_gpu.jl [Float32] [Float64]
# Heston in CudaMode, inputs (S0, r, σ, σ₀, κ, ρ, θ).
# 1. Every method: the gradient of the sum of a smile of 101 strikes on the device (the shape of a calibration loss),
#    with its relative error against the Float64 ForwardDiff gradient on the host.
# 2. CosMethod(2^10): the gradient of a price, of the sum of a smile, and the Jacobian of the smile.
# Every row runs in a process of its own: on a small GPU one case can fill the memory pool (CosDensityMethod did, before #106), and
# the pressure slows the cases measured after it in the same process by up to 10x.
# ENV["FFT_AD_ENZYME"] = "1" adds the Enzyme columns. On CUDA 6.5.1 with Enzyme 0.13.221 they fail on every method
# (EnzymeAD/Enzyme.jl#4094).
using CUDA, BenchmarkTools, FinancialFFT, FinancialMonteCarlo, ForwardDiff, Zygote, Mooncake, Printf
import Enzyme

CUDA.allowscalar(false)
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 1.0
const WITH_ENZYME = get(ENV, "FFT_AD_ENZYME", "0") == "1"
const METHODS = ["LewisMethod(400, 4001)" => LewisMethod(400.0, 4001), "CosMethod(2^10)" => CosMethod(2^10), "CarrMadanLewisMethod(400, 14)" => CarrMadanLewisMethod(400.0, 14), "CarrMadanMethod(400, 16)" => CarrMadanMethod(400.0, 16), "CosDensityMethod()" => CosDensityMethod(), "FFTDensityInverter()" => FFTDensityInverter()]
const Ks = collect(range(60.0, 160.0, length = 101))
const X64 = [100.0, 0.02, 0.3, 0.2, 1.5, -0.7, 0.04]
heston(x) = HestonProcess(x[3], x[4], zero(x[3]), x[5], x[6], x[7])
function smile(method, ::Type{FT}, device) where {FT}
    Kd = device ? CuArray(FT.(Ks)) : FT.(Ks)
    calls = device ? CuArray(Ks .>= 100) : Ks .>= 100
    payoff = FinancialMonteCarlo.EuropeanOptionSmile(one(FT), Kd, calls)
    m = device ? FinancialMonteCarlo.with_mode(method, FinancialMonteCarlo.CudaMode()) : method
    return x -> pricer(heston(x), Underlying(x[1], FT(0.01)), ZeroRate(x[2]), m, payoff)
end
smile_sum(method, ::Type{FT}, device) where {FT} = (s = smile(method, FT, device); x -> sum(s(x)))
timed(thunk) = (thunk(); @belapsed CUDA.@sync $thunk())
ratio(t, t0) = @sprintf("%.2g", t / t0)
mooncake(f, x) = (c = Mooncake.prepare_gradient_cache(f, x); () -> Mooncake.value_and_gradient!!(c, f, x)[2][2])
# each entry builds the thunk to time (Mooncake prepares its cache once, outside the timing)
enzyme(mode) = (f, x) -> (WITH_ENZYME || error("not run"); () -> only(Enzyme.gradient(mode, Enzyme.Const(f), x)))
const BACKENDS = ["ForwardDiff" => (f, x) -> (() -> ForwardDiff.gradient(f, x)), "Zygote" => (f, x) -> (() -> Zygote.gradient(f, x)[1]), "Mooncake" => mooncake, "Enzyme forward" => enzyme(Enzyme.Forward), "Enzyme reverse" => enzyme(Enzyme.Reverse)]
short(e, n) = first(split(sprint(showerror, e), '\n'))[1:min(end, n)]

# one row of table 1
function method_row(::Type{FT}, name) where {FT}
    method = Dict(METHODS)[name]
    f = smile_sum(method, FT, true)
    x = FT.(X64)
    ref = ForwardDiff.gradient(smile_sum(method, Float64, false), X64)
    t0 = try
        timed(() -> f(x))
    catch e
        return string("| `", name, "` | fails: ", short(e, 80), " |")
    end
    cells = map(BACKENDS) do (b, build)
        try
            g = build(f, x)
            err = maximum(abs, Array(g()) .- ref) / maximum(abs, ref)
            @sprintf("%s (%.0e)", ratio(timed(g), t0), err)
        catch e
            println(stderr, name, " ", b, ": ", short(e, 200))
            "fails"
        end
    end
    return string("| `", name, "` | ", BenchmarkTools.prettytime(t0 * 1e9), " | ", join(cells, " | "), " |")
end

# table 2
function cos_tasks(::Type{FT}) where {FT}
    cos = CosMethod(2^10; mode = FinancialMonteCarlo.CudaMode())
    x = FT.(X64)
    one_price(x) = pricer(heston(x), Underlying(x[1], FT(0.01)), ZeroRate(x[2]), cos, EuropeanOption(one(FT), FT(105)))
    s, ssum = smile(CosMethod(2^10), FT, true), smile_sum(CosMethod(2^10), FT, true)
    t_price, t_smile = timed(() -> one_price(x)), timed(() -> s(x))
    lines = [string(FT, ", CosMethod(2^10): a price takes ", BenchmarkTools.prettytime(t_price * 1e9), ", a smile ", BenchmarkTools.prettytime(t_smile * 1e9)), "| Task (GPU) | ForwardDiff | Zygote |", "|:--|--:|--:|"]
    for (task, f, t0, forward, reverse) in (("gradient of a price, 7 inputs", one_price, t_price, ForwardDiff.gradient, Zygote.gradient), ("gradient of the sum of a smile of 101 strikes, 7 inputs", ssum, t_smile, ForwardDiff.gradient, Zygote.gradient), ("Jacobian of a smile, 101 × 7", s, t_smile, ForwardDiff.jacobian, Zygote.jacobian))
        push!(lines, string("| ", task, " | ", ratio(timed(() -> forward(f, x)), t0), " | ", ratio(timed(() -> reverse(f, x)), t0), " |"))
    end
    return join(lines, '\n')
end

child(args...) = readchomp(addenv(`$(Base.julia_cmd()) --project=$(Base.active_project()) $(@__FILE__) $(args)`, "FFT_AD_ENZYME" => get(ENV, "FFT_AD_ENZYME", "0")))
if get(ARGS, 1, "") == "--row"
    print(method_row(getfield(Base, Symbol(ARGS[2])), ARGS[3]))
elseif get(ARGS, 1, "") == "--tasks"
    print(cos_tasks(getfield(Base, Symbol(ARGS[2]))))
else
    types = [getfield(Base, Symbol(a)) for a in ARGS if a in ("Float32", "Float64")]
    println(CUDA.name(CUDA.device()), " | CUDA.jl ", pkgversion(CUDA), " | Mooncake ", pkgversion(Mooncake), " | Enzyme ", pkgversion(Enzyme), " | Zygote ", pkgversion(Zygote), " | ForwardDiff ", pkgversion(ForwardDiff))
    for FT in (isempty(types) ? [Float32, Float64] : types)
        println("\n", FT, ", gradient of the sum of a smile: time of the gradient / time of the price (relative error against the Float64 ForwardDiff gradient on the host)")
        println("| Method | price | ", join(first.(BACKENDS), " | "), " |")
        println("|:--|--:|", repeat("--:|", length(BACKENDS)))
        for (name, _) in METHODS
            println(try
                child("--row", string(FT), name)
            catch e
                string("| `", name, "` | the process failed: ", short(e, 80), " |")
            end)
            flush(stdout)
        end
        println("\n", child("--tasks", string(FT)))
        flush(stdout)
    end
end
