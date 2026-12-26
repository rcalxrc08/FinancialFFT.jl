# Prototype of the study of #99: rounding and number of nodes of the Lewis sum, the control variate inside it, and one shifted contour a side.
# Run with `julia --project state/2026-12-26-issue-99-floor.jl 64 2` (float size, positions in `models`); about a minute a model.
using FinancialFFT, FinancialMonteCarlo, Printf
const F = FinancialFFT;
const FMC = FinancialMonteCarlo;
const SF = Base.loaded_modules[Base.PkgId(Base.UUID("276daf66-3868-5448-9aa4-cd146d93841b"), "SpecialFunctions")]
setprecision(BigFloat, 160)
Ψ(z, m, T, c) = F.characteristic_exponent_i(z, m, T) - z * c
N_(x) = SF.erfc(-x / sqrt(oftype(x, 2))) / 2
# undiscounted time value: put below the forward, call above
function bs_otm(Fw, K, σ, T)
    s = σ * sqrt(T)
    d1 = log(Fw / K) / s + s / 2
    d2 = d1 - s
    K >= Fw ? Fw * N_(d1) - K * N_(d2) : K * N_(-d2) - Fw * N_(-d1)
end
w(j, FT) = j == 1 ? FT(1) / 2 : FT(1)
function lewis_sum(m, T, k, v, term)
    h = v[2]
    s = zero(h)
    for j in eachindex(v)
        s += w(j, typeof(h)) * real(cis(-v[j] * k) * term(complex(one(h) / 2, v[j]))) / (v[j]^2 + one(h) / 4)
    end
    s * h / oftype(h, pi)
end
function lewis(m, Fw, K, T, v, _)
    k = log(K / Fw)
    c = F.characteristic_exponent_i(1, m, T)
    I = sqrt(Fw * K) * lewis_sum(m, T, k, v, z -> exp(Ψ(z, m, T, c)))
    min(Fw, K) - I
end
function cv(m, Fw, K, T, v, σ, mode)
    k = log(K / Fw)
    r = BlackScholesProcess(σ)
    c = F.characteristic_exponent_i(1, m, T)
    cr = F.characteristic_exponent_i(1, r, T)
    term = mode == :sub ? (z -> exp(Ψ(z, m, T, c)) - exp(Ψ(z, r, T, cr))) : (z -> (a = Ψ(z, r, T, cr); exp(a) * expm1(Ψ(z, m, T, c) - a)))
    bs_otm(Fw, K, σ, T) - sqrt(Fw * K) * lewis_sum(m, T, k, v, term)
end
# the contour through the saddle point s of exp(Ψ(s) - s k): the residues at 0 and 1 are the intrinsic value
function saddle_point(m, k, T)
    c = F.characteristic_exponent_i(1, m, T)
    hi, lo = F.exponential_moment_bound(m, 1, T), -F.exponential_moment_bound(m, -1, T)
    best, sbest = Inf, k >= 0 ? 1.5 : -0.5
    for x in exp2.(-6:0.05:8)
        s = k >= 0 ? 1 + x : -x
        (k >= 0 ? s < 1 + 0.98 * (hi - 1) : s > 0.98 * lo) || continue
        f = try
            real(F.characteristic_exponent_i(s, m, T)) - s * c - s * k - log(s * (s - 1))
        catch
            Inf
        end
        isfinite(f) && f < best && ((best, sbest) = (f, s))
    end
    sbest
end
function saddle(m, Fw, K, T, v, s)
    k = log(K / Fw)
    c = F.characteristic_exponent_i(1, m, T)
    h = v[2]
    t = zero(h)
    s = oftype(h, s)
    for j in eachindex(v)
        z = complex(s, v[j])
        t += w(j, typeof(h)) * real(exp(Ψ(z, m, T, c) - z * k) / (z * (z - 1)))
    end
    K * t * h / oftype(h, pi)
end
conv(FT, m::BlackScholesProcess) = BlackScholesProcess(FT(m.σ))
conv(FT, m) = Base.typename(typeof(m)).wrapper((FT(getfield(m, f)) for f in fieldnames(typeof(m)))...)
const models = ["BS" => BlackScholesProcess(0.2), "Heston" => HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04), "HestonDAX" => HestonProcess(0.9, 0.3, 0.0, 1.5, -0.7, 0.09), "Merton" => MertonProcess(0.15, 0.5, -0.1, 0.15), "Kou" => KouProcess(0.15, 1.0, 0.4, 12.0, 8.0), "VG" => VarianceGammaProcess(0.2, -0.1, 0.05), "NIG" => NormalInverseGaussianProcess(0.2, -0.1, 0.1)]
# The fewest nodes in hindsight for an absolute error eps_: the largest step, then the smallest cutoff
function nodes_needed(price, ref, eps_, A0)
    err(A, h) = maximum(abs.(price((0:ceil(Int, A/h)) .* h) .- ref))
    h = A0 / 6000
    while h < A0 && err(A0, h * 1.1) < eps_ / 2
        h *= 1.1
    end
    A = A0
    while A > h && err(A / 1.1, h) < eps_
        A /= 1.1
    end
    return ceil(Int, A / h) + 1
end

const FT = ARGS[1] == "32" ? Float32 : Float64
for (name, m) in models[parse.(Int, split(ARGS[2], ","))], T in (0.05, 1.0)
    σ = F.control_reference(nothing, m, T).σ
    A, _ = F.quadrature_grid(LewisMethod(1e-10; N_max = 2^24 + 1).grid, LewisMethod(1.0, 3), m, Underlying(100.0), ZeroRate(0.0), FMC.EuropeanOptionSmile(T, [60.0, 150.0], [true, true]))
    v = FT.((0:1000) .* (min(A, 1500.0) / 1000))
    v = (0:1000) .* v[2]
    vb = BigFloat.(v)
    mf = conv(FT, m)
    mb = conv(BigFloat, mf)
    S0 = FT(100)
    for side in (1, -1)
        xs = side .* (0.5, 1.0, 2.0, 3.0, 4.0)
        Ks = FT[100 * exp(x * σ * sqrt(T)) for x in xs]
        s = saddle_point(m, 2.1 * side * σ * sqrt(T), T)
        s = FT(side > 0 ? 1 + 0.75 * (s - 1) : 0.75 * s)
        # rounding: against BigFloat on the same nodes, relative to the price
        price = [Float64(saddle(mb, big(S0), big(K), big(FT(T)), vb, big(s))) for K in Ks]
        rounding(f, args...) = maximum(abs(Float64(f(mf, S0, K, FT(T), v, args...) - f(mb, big(S0), big(K), big(FT(T)), vb, map(a -> a isa Symbol ? a : big(a), args)...))) / p for (K, p) in zip(Ks, price))
        @printf("%-9s T%.2f %-5s smallest price %.0e, relative rounding: lewis %.0e, control variate in the sum %.0e, contour %.0e", name, T, side > 0 ? "calls" : "puts", minimum(price), rounding(lewis, FT(0)), rounding(cv, FT(σ), :sub), rounding(saddle, s))
        if FT == Float64
            fine = (0:8000) .* (min(A, 1500.0) / 8000)
            ref = [saddle(m, S0, K, T, fine, s) for K in Ks]
            for ε in (1e-3, 1e-6)
                n(f, args...) = nodes_needed(w -> [f(m, S0, K, T, w, args...) for K in Ks], ref, ε, min(A, 1500.0))
                @printf(", nodes at %.0e: control variate %d, contour %d", ε, n(cv, σ, :sub), n(saddle, s))
            end
        end
        println()
    end
end
