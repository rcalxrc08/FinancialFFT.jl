# Prototype of the bound of issue #151 (state/2026-12-26-issue-151.md), not part of the package. Needs ForwardDiff.
# analytic_tail(model, T, geometry(model, S0, r, d, T, K, tail, j, binary), j, N) bounds |Σ_{k>N} θ_j ∂q_k/∂θ_j|, j over S0, r, d and the
# fields of the model.
using FinancialFFT, FinancialMonteCarlo, ForwardDiff, Random, Printf, Statistics
const F = FinancialFFT; const FMC = FinancialMonteCarlo
# A majorant from U on: value at U and exponent m, f(u) <= v (u/U)^m for every u >= U.
struct Maj; v::Float64; m::Float64; end
×(a::Maj, b::Maj) = Maj(a.v*b.v, a.m+b.m)
pw(U, m=1) = Maj(U^m, m)
params(m) = Float64[getfield(m, f) for f in fieldnames(typeof(m))]
rebuild(m, p) = typeof(m).name.wrapper(p...)

# envelope(model,T,U) -> (L, p, D, Du): for u >= U, |φ(u)| <= exp(L) (U/u)^p ; |∂θj Ψ| under the majorants of D[j]; |∂u Ψ| under Du
function envelope(m::BlackScholesProcess, T, U)
    σ = m.σ
    (-σ^2*T*U^2/2, σ^2*T*U^2, [[Maj(σ*T*U^2,2)]], [Maj(σ^2*T*U,1)])
end
function envelope(m::MertonProcess, T, U)
    σ, λ, μ, s = params(m); e = exp(-s^2*U^2/2)
    (-T*(σ^2*U^2/2 + λ*(1-e)), σ^2*T*U^2, [[Maj(σ*T*U^2,2)], [Maj(T*(1+e),0)], [Maj(T*λ*U*e,1)], [Maj(T*λ*s*U^2*e,2)]],
     [Maj(σ^2*T*U,1), Maj(T*λ*s^2*U*e,1), Maj(T*λ*abs(μ)*e,0)])
end
function envelope(m::KouProcess, T, U)
    σ, λ, p, a, b = params(m); qa, qb = U^2/(a^2+U^2), U^2/(b^2+U^2)
    (-T*(σ^2*U^2/2 + λ*(p*qa+(1-p)*qb)), σ^2*T*U^2,
     [[Maj(σ*T*U^2,2)], [Maj(T,0)], [Maj(2T*λ,0)], [Maj(T*λ*p*U/(a^2+U^2),1)], [Maj(T*λ*(1-p)*U/(b^2+U^2),1)]],
     [Maj(σ^2*T*U,1), Maj(T*λ*(p*a/(a^2+U^2)+(1-p)*b/(b^2+U^2)),0)])
end
function envelope(m::VarianceGammaProcess, T, U)
    σ, θ, κ = params(m); A = σ^2*κ/2; B = abs(θ*κ); d = 1+A*U^2; el = 2A*U^2/d
    lz = log(hypot(d, B*U))
    (-(T/κ)*log(d), (T/κ)*el, [[Maj(T*σ*U^2/d,2-el)], [Maj(T*U/d,1-el)], [Maj(T/κ^2*lz,2/lz), Maj(T/κ^2*pi/2,0), Maj(2T/κ^2,0)]],
     [Maj(T/κ*(2A*U+B)/d,1-el)])
end
function envelope(m::NormalInverseGaussianProcess, T, U)
    σ, θ, κ = params(m); A = σ^2*κ; B = abs(2θ*κ); r = sqrt(1+A*U^2); el = A*U^2/r^2
    (T*(1-r)/κ, T/κ*A*U^2/r, [[Maj(T*σ*U^2/r,2-el)], [Maj(T*U/r,1-el)], [Maj(T/(2κ^2)*sqrt(r^2+B*U),1), Maj(3T/(2κ^2),0)]],
     [Maj(T/(2κ)*(2A*U+B)/r,1-el)])
end
# Heston: X given the variance path is Gaussian, |φ(u)| <= E exp(-(1-ρ²)u² ∫V/2) (CIR), and the Riccati equation of B
# linearised along itself, Re B <= -B_G
function envelope(m::HestonProcess, T, U)
    σ, σ0, λ, κ, ρ, θ = params(m); k = κ+λ; c = 1-ρ^2; v0 = σ0^2
    h = sqrt(k^2+σ^2*c*U^2); q = exp(-h*T)
    BG = c*U^2*(1-q)/((h+k)+(h-k)*q)
    # ∫₀ᵀ B_G = (2/σ²) log w, w = e^{(h-k)T/2} ((h+k)+(h-k)q)/(2h) 
    IB = (2/σ^2)*((h-k)*T/2 + log(((h+k)+(h-k)*q)/(2h)))
    L = -v0*BG - κ*θ*IB
    x = h*T/2
    J1 = 2/h*tanh(x)                       # sup over τ <= T of ∫ C(s)/C(τ) ds
    y = min(x, 1.1996786402577339); J2 = (y*sech(y)^2+tanh(y))/h
    αh = U*sqrt(1+U^2)/2                   # |α|/2, elasticity <= 2
    B = Maj(αh*J1, 2)
    w = κ*θ*T + v0                          # weight of a bound uniform in τ: κθ∫ + v0
    dk = Maj(J2,0)×B
    dσ = [Maj(abs(ρ)*J2,0)×pw(U)×B, Maj(σ*J2,0)×B×B]
    dρ = Maj(σ*J2,0)×pw(U)×B
    s(f, M) = Maj(f*M.v, M.m)
    D = [[s(w,M) for M in dσ], [s(2σ0,B)], [s(w,dk)], [s(θ*T,B), s(w,dk)], [s(w,dρ)], [s(κ*T,B)]]
    Du = [Maj(w*J2*(U+1/2),1), s(w, Maj(abs(ρ)*σ*J2,0)×B)]
    (L, -L, D, Du)
end

# ---- one term. geometry g: a_K, W, l, h, x and P with their directional derivatives (relative direction)
struct Geo; P; dP; W; dW; l; dl; h; dh; x; dx; binary::Bool; end
function geometry(model, S0, r, d, T, K, tail, j, optbin)
    p = params(model); z0 = vcat([S0, r, d], p)
    FT = Float64; logt = log(tail)
    opt = F.chernoff_optima(model, T, logt, 1.0, sqrt(eps()))
    function geo(t)
        z = [i == j ? z0[i]*(1+t) : z0[i]+zero(t) for i in eachindex(z0)]
        mo = rebuild(model, z[4:end]); drift = (z[2]-z[3])*T
        a, b = F.chernoff_range(mo, T, drift, logt, opt...)
        x = drift - F.characteristic_exponent_i(1, mo, T) - a
        aK = a + log(z[1]/K); W = b-a
        l = F.cos_payoff_length(aK, W); h = F.cos_payoff_end(aK, W)
        P = (optbin ? 1 : K)*exp(-z[2]*T)
        [P, W, l, h, x]
    end
    v = geo(0.0); dv = ForwardDiff.derivative(geo, 0.0)
    Geo(v[1],dv[1],v[2],dv[2],v[3],dv[3],v[4],dv[4],v[5],dv[5],optbin)
end
# envelopes of |c| and |c'| at u: vectors of majorants
function coeff(g::Geo, U)
    w = abs(g.dW/g.W); φ1 = abs(g.dl - g.l*g.dW/g.W)
    if g.binary
        c = Maj(2*min(g.l,1/U), g.l < 1/U ? 0.0 : -1.0)
        return c, [Maj(2φ1,0), Maj(c.v*w,c.m)]
    end
    el = 2U^2/(1+U^2); q = sqrt(1+1/U^2); den = 1+U^2
    A, H = exp(g.h-g.l), exp(g.h)
    c = Maj(2*(A+H*q)/den, -el)
    c, [Maj(2*(A*abs(g.dh-g.dl)+H*(abs(g.dh)*q+w/U))/den, -el), Maj(2*H*φ1*U*q/den, -el/2), Maj(c.v*2w*U^2/den, -el)]
end
Dj(D, j, model) = j <= 3 ? Maj[] : [Maj(abs(params(model)[j-3])*M.v, M.m) for M in D[j-3]]
# certified bound of |Σ_{k>N} q_k'| ; also of the price series
function analytic_tail(model, T, g::Geo, j, N)
    U = N*pi/g.W; U >= 1 || return Inf
    L, p, D, Du = envelope(model, T, U)
    c, dc = coeff(g, U); w = abs(g.dW/g.W)
    pieces = copy(dc)
    push!(pieces, Maj(c.v*abs(g.dP/g.P-g.dW/g.W), c.m), c×Maj(abs(g.dx-g.x*g.dW/g.W)*U,1))
    for M in Dj(D,j,model); push!(pieces, c×M); end
    for M in Du; push!(pieces, c×M×Maj(w*U,1)); end
    s = 0.0
    for M in pieces
        M.v == 0 && continue
        q = p - M.m; q > 1 || return Inf
        s += M.v*N/(q-1)
    end
    g.P/g.W*exp(L)*s
end
# |q_k'| bounded with the exact |φ| and |∂Ψ| at u_k and the coefficient envelope (strike phase dropped), or exact signed
function terms(model, T, g::Geo, j, ks)
    p0 = params(model)
    map(ks) do k
        u = k*pi/g.W; du = -u*g.dW/g.W
        f(t) = begin
            p = [i == j-3 ? p0[i]*(1+t) : p0[i]+zero(t) for i in eachindex(p0)]
            w_ = F.characteristic_exponent_i((u+t*du)*im, rebuild(model,p), T)
            [real(w_), imag(w_)]
        end
        ψ = f(0.0); dψ = ForwardDiff.derivative(f, 0.0)
        dΛ = complex(dψ[1], dψ[2] + g.x*du + u*g.dx)
        c, dc = coeff(g, u)
        maj = g.P/g.W*exp(ψ[1])*(sum(M.v for M in dc) + c.v*abs(g.dP/g.P-g.dW/g.W+dΛ))
        # exact term
        q(t) = begin
            P,W,l,h,x = g.P+t*g.dP, g.W+t*g.dW, g.l+t*g.dl, g.h+t*g.dh, g.x+t*g.dx
            uu = k*pi/W; ψt = f(t)
            cc = g.binary ? 2*sin(uu*l)/uu : 2*(exp(h-l)-exp(h)*(cos(uu*l)-sin(uu*l)/uu))/(1+uu^2)
            P/W*cc*exp(ψt[1])*cos(uu*x+ψt[2])
        end
        (maj, ForwardDiff.derivative(q, 0.0))
    end
end
