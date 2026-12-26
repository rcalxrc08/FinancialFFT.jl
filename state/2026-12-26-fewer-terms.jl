# Prototype of the Lewis sum with a Black Scholes control variate (state/2026-12-26-fewer-terms.md), not part of the package.
# k = log(K / F), Ψ(z) = ψ(z) - z ψ(1), prices are undiscounted calls over the forward. lcv_auto gives the step h, the number of terms n and the
# variance v of the control variate from a tolerance ε on w times the price (w = S0 e^{-dT}).
using FinancialFFT, FinancialMonteCarlo, FinancialToolbox
const F = FinancialFFT
psi(m,T)=(c=F.characteristic_exponent_i(1,m,T); z->F.characteristic_exponent_i(z,m,T)-z*c)
N01(x)=FinancialToolbox.normcdf(x)
bscall(k,v)= v<=0 ? max(1-exp(k),0.0) : (s=sqrt(v); d=-k/s+s/2; N01(d)-exp(k)*N01(d-s))
# --- schemes, returning undiscounted call/F at log-moneyness ks from frequencies 1..N
# trapezoid of the Lewis integral with n nodes u=0,h,..., with (v>0) or without control variate
function lewis(Ψ,ks,h,n,v)
    u=h.*(0:n-1); a=[exp(Ψ(complex(.5,x))) - (v>0 ? exp(-v/2*(x^2+.25)) : 0.0) for x in u]
    [ (v>0 ? bscall(k,v) : 1.0) - exp(k/2)*h/pi*sum((j==1 ? .5 : 1.)*real(a[j]*cis(-u[j]*k))/(u[j]^2+.25) for j in 1:n) for k in ks]
end
cvvar(Ψ)=-8*real(Ψ(.5))
# automatic, model-agnostic choice for Lewis + control variate: aliasing by Chernoff bounds of the time value, truncation by the modulus
function lcv_auto(m,T,ks,w,ε,bounds=nothing)
    Ψ=psi(m,T); v=cvvar(Ψ); Bp=min(F.exponential_moment_bound(m,1,T),1e3); Bm=min(F.exponential_moment_bound(m,-1,T),1e3)
    bounds===nothing || ((Bp,Bm)=bounds)
    bounds===nothing || ((Bp,Bm)=(max(bounds[1],1+1e-6),max(bounds[2],1e-6)))
    lt=log(w*4/ε)   # each side ε/4... first copy; geometric rest included below
    function best(f,a,b)
        g=(sqrt(5)-1)/2
        for _ in 1:40; c=b-g*(b-a); d=a+g*(b-a); fd=f(d); (!isfinite(fd) || f(c)<fd) ? (b=d) : (a=c); end
        f((a+b)/2)
    end
    # sup over s of the bound on max(model, BS): distance for the model and for BS, the larger
    bsΨ(s)=v/2*(s^2-s)
    right(Ψ,k,B)=best(s->(Ψ(s)+ (s-1)*log((s-1)/s)-log(s) + lt + k/2)/(s-.5)-k, 1+1e-9, 1+(B-1)*.9999)
    left(Ψ,k,B)=best(s->(Ψ(-s)+ s*log(s/(1+s))-log(1+s) + lt + k/2)/(s+.5)+k, 1e-9, B*.9999)
    L=maximum(max(right(Ψ,k,Bp),right(bsΨ,k,1e3),left(Ψ,k,Bm),left(bsΨ,k,1e3)) for k in extrema(ks))
    h=2pi/L; km=maximum(ks)
    t(x)=abs(exp(Ψ(complex(.5,x)))-exp(-v/2*(x^2+.25)))/(x^2+.25)
    # tail of the modulus on the nodes themselves
    n=16; while n<2^18 && t(h*n)*n*h*w>ε*1e-3; n*=2; end
    s=0.0; j=n; while j>0; s+=w*exp(km/2)*h/pi*t(h*j); s>ε/2 && break; j-=1; end
    h,j+1,v,L
end

# end of the moment strip on the side sgn from ψ alone. Discs centred on the real axis, marched outwards from [0, 1]: M analytic in the disc <=> its mean on
# the circle is M(centre) (and M e^{-i n t} has zero mean for n = 1..2). NaN, overflow or a mismatch reject the radius.
const NC=64; const calls=Ref(0)
function disc_ok(Ψ,sgn,s0,r)
    c=real(Ψ(complex(sgn*s0,0.0))); calls[]+=1; a=b=0.0
    for j in 0:NC÷2-1                      # the lower half circle is the conjugate
        t=2pi*(j+.5)/NC; z=Ψ(complex(sgn*(s0+r*cos(t)),sgn*r*sin(t))); calls[]+=1
        (isfinite(z) && real(z)-c<=6) || return false
        m=exp(z-c); a+=real(m); b+=real(m*cis(t))
    end
    abs(2a/NC-1)<1e-9 && abs(2b/NC)<1e-9
end
function strip_end(m,T,sgn)
    Ψ=psi(m,T); s0=sgn>0 ? .5 : .0; r=.4; sgn>0 || (r=.4)
    while !disc_ok(Ψ,sgn,s0,r); r/=2; r<1e-3 && return s0; end
    while s0<2e3
        s1=s0+.7*r; r1=1.5*r; n=0          # the new centre is inside the last good disc
        while !disc_ok(Ψ,sgn,s1,r1)
            r1/=1.6; n+=1
            r1<.01*s1 && return s0+.95*r
        end
        s0,r=s1,r1
    end
    s0
end

function example()
    m, T, S0, ε = HestonProcess(3.36, sqrt(0.1957), 0.0, 15.66, -0.512, 0.0746), 1.0, 100.0, 1e-6
    ks = log.((70.0:10:130) ./ S0)
    h, n, v, _ = lcv_auto(m, T, ks, S0, ε)
    prices = S0 .* lewis(psi(m, T), ks, h, n, v)
    reference = [pricer(m, Underlying(S0, 0.0), ZeroRate(0.0), CosMethod(2^13), EuropeanOption(T, S0 * exp(k), true)) for k in ks]
    return n, maximum(abs.(prices .- reference))
end
