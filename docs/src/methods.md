```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide 01</span> Six ways to invert a characteristic function</p>
```

# Methods

Every method is a configurator struct passed to `pricer`, in the place of the `MonteCarloConfiguration` of
FinancialMonteCarlo.jl. All of them price every payoff and model of the package.

```@raw html
<div class="fc-meta"><span>Lewis</span><span>COS</span><span>Carr–Madan</span><span>densities</span><span class="is-live">computed at build time</span></div>
<nav class="fc-toc">
<a href="#Choosing-a-method"><b>01</b>Choosing a method</a>
<a href="#Truncation-range"><b>02</b>Truncation range</a>
<a href="#Parameters-from-a-tolerance"><b>03</b>Parameters from a tolerance</a>
<a href="#Many-prices-of-one-model"><b>04</b>Many prices of one model</a>
<a href="#Floating-point-types"><b>05</b>Floating-point types</a>
<a href="#Densities"><b>06</b>Densities</a>
</nav>
</div>
```

| Method | Constructor | How it works |
|:--|:--|:--|
| [`LewisMethod`](@ref) | `LewisMethod(A, N)` | Direct quadrature of the Lewis formula on `N` nodes in `[-A, A]` |
| [`CosMethod`](@ref) | `CosMethod(N)` | Cosine expansion of the put with `N` terms, the truncation range is computed from the model |
| [`CarrMadanLewisMethod`](@ref) | `CarrMadanLewisMethod(A, Npow)` | One FFT of the Lewis integrand on `2^Npow` nodes, then Lagrange interpolation on six nodes at the strikes |
| [`CarrMadanMethod`](@ref) | `CarrMadanMethod(A, Npow, α = 0.75)` | One FFT of the damped call transform on `2^Npow` nodes, then Lagrange interpolation on six nodes at the strikes |
| [`ControlVariate`](@ref) | `ControlVariate(method)` | Any of the methods on the difference between the model and Black–Scholes, whose closed form is added back |
| [`CosDensityMethod`](@ref) | `CosDensityMethod(N = 128, M = 2^10)` | Cosine expansion of the density with `N` terms, then Simpson's rule for the put on `M` intervals |
| [`FFTDensityInverter`](@ref) | `FFTDensityInverter(N = 14, M = 2^10)` | One complex-to-real FFT on `2^N` points for the density, from the characteristic function on `2^(N-1) + 1` frequencies, then Simpson's rule for the put on `M` intervals |

All of them agree with the closed formula of Black and Scholes:

```@example methods
using FinancialFFT, FinancialMonteCarlo, FinancialToolbox

S0, K, r, d, T, σ = 100.0, 105.0, 0.02, 0.01, 1.1, 0.2
und = Underlying(S0, d)
model = BlackScholesProcess(σ)
zero_rate = ZeroRate(r)
option = EuropeanOption(T, K)
exact = blsprice(S0, K, r, T, σ, d)

methods = [LewisMethod(600.0, 20000), CosMethod(2^12), CarrMadanLewisMethod(600.0, 16), CarrMadanMethod(400.0, 18), CosDensityMethod(), FFTDensityInverter()]
[nameof(typeof(method)) => abs(pricer(model, und, zero_rate, method, option) - exact) for method in methods]
```

The error depends on how many times a method evaluates the characteristic exponent, which is most of its cost. COS
converges exponentially and reaches the rounding floor with a few dozen terms; Lewis does too, once its nodes cover
the decay of the integrand; the Carr-Madan methods stop at the error of the interpolation on the strike grid, and the two
density methods at the error of Simpson's rule on `M` intervals. Below the dashed line, about `eps(S0) ≈ 1.4e-14`, the
differences are Float64 rounding, not convergence: the prices subtract an integral from a number of the order of `S0`,
so their last bit moves with `N`, the CPU and the Julia version:

![Error against Black and Scholes as a function of the evaluations of the characteristic exponent](assets/figures/convergence-light.svg)![Error against Black and Scholes as a function of the evaluations of the characteristic exponent](assets/figures/convergence-dark.svg)

## Choosing a method

- `LewisMethod` and `CosMethod` are the most accurate. Every method is differentiable with every back-end, Zygote included, see [Automatic differentiation](@ref).
- `CosMethod` has no range parameter: its range comes from the tails of the model (see [Truncation range](#Truncation-range)). Each strike of a smile has the range it would have alone, of the same width for all of them, and they still share the characteristic function and the coefficients of the series ([One range per strike](@ref)): a smile needs no more terms than one of its options, and gives the same prices. It expands the put and recovers the call by parity, so calls stay accurate on models with a heavy right tail. On the CPU each strike sums the series with a Clenshaw recurrence ([Summing the series of a smile](@ref)), at the cost of one `sincos` instead of one `cos` per term: in Black Scholes with `N = 2^12`, a smile of 100 strikes costs about 3.5 times a single option, rather than about 18. On the GPU the series stays one broadcast over terms and strikes.
- `LewisMethod` evaluates the characteristic function on the nodes in `[0, A]` only, since the integrand is even. It prices the strikes of a smile from one set of these evaluations: on the CPU each strike sums the quadrature with a Clenshaw recurrence (in Reinsch's form, which stays accurate at the money), at the cost of one `sincos` per strike instead of an `exp` and a `cos` per node, about 6 times faster for smiles of 100-500 strikes with `N = 20000`.
- `CarrMadanLewisMethod` and `CarrMadanMethod` run one FFT for all strikes, so their cost does not grow with the number of strikes; prices between the nodes of the strike grid come from Lagrange polynomials on six nodes, of order `h⁶` in the step `h = π / A` of the grid, which is what limits their accuracy. The interpolant is continuous but its derivatives in the strike jump at the nodes, by about 1e-8 for `CarrMadanLewisMethod(600, 16)`.
- `CarrMadanMethod` needs `A / 2^Npow` to be small with respect to the damping, which is capped by the exponential moments of the model (see [Moments and the wings of the smile](@ref)). Both Carr-Madan methods can choose `A` and `Npow` from a price tolerance, `LewisMethod` its `A` and `N`, and `CosMethod` its `N`, see [below](#Parameters-from-a-tolerance).
- `CosDensityMethod` and `FFTDensityInverter` price with their [`density`](@ref), the cosine expansion and the FFT inversion: they need no range parameter, and the strikes of a smile share the density, so a smile costs one density and one Simpson's rule per strike. Their error is the one of Simpson's rule on `M` intervals (about `1e-9` with the default `M = 2^10`), and they are slower than `CosMethod`, which integrates the payoff exactly against the cosine expansion: their purpose is to price with the densities that other estimators use.

```@example methods
model = MertonProcess(σ, 5.0, 0.03, 0.02)
pricer(model, und, zero_rate, FFTDensityInverter(), option) - pricer(model, und, zero_rate, LewisMethod(600.0, 20000), option)
```


## Summing the series of a smile

`CosMethod` and `LewisMethod` price each strike of a smile as a sum of a few hundred to a few thousand terms of the
form ``c_k \cos(k \theta + \varphi)``. The coefficients ``c_k`` come from the characteristic function and are shared by
every strike; only ``\theta`` and ``\varphi`` change from strike to strike. On the CPU the package does not evaluate one
cosine per term. It sums the series with the recurrence of Clenshaw (1955), which needs one `sincos` per strike and one
multiply-add per term.

Near ``\theta = 0``, which `LewisMethod` reaches at the money, the plain recurrence loses digits to cancellation. There
the package switches to Reinsch's form of the recurrence (Gentleman, 1969; Oliver, 1977), which keeps the error at the
level of rounding.

**Several strikes in one loop.** Each step of the recurrence needs the result of the step before, so one strike leaves
most of the processor idle while it waits. The package runs four strikes in the same loop, and eight points for the
real series of [`CosDensityMethod`](@ref). The recurrences are independent, so the processor overlaps them (Fog,
*Instruction tables*). A whole calibration loss gets 18-25% faster. Four strikes per loop was the fastest choice on every
processor measured: Intel with AVX2 and with AVX-512, and Arm.

**Derivatives.** Zygote and Mooncake use derivative rules written for these sums, so they do not record the loop step
by step.

With ForwardDiff, ``\theta`` itself can carry derivatives: the range of `CosMethod` depends on the model parameters. The
derivative of the sum with respect to ``\theta`` is a series of the same kind, with coefficients ``i k c_k``. So the
package moves it into the coefficients, and the recurrence always runs with a plain number for ``\theta``. The gradient
of a Heston smile in three parameters gets 1.5 times faster on Julia 1.12, and 2.4 times on Julia 1.13. The gain is
larger on 1.13 because its compiler handles recurrences on dual numbers of three or four partials badly
([JuliaLang/julia#65855](https://github.com/JuliaLang/julia/issues/65855)).

On the GPU the series stays one broadcast over terms and strikes.

## Truncation range

`CosMethod`, `CosDensityMethod` and `FFTDensityInverter` work on a finite interval `[a, b]` of the log-return
``X = \log(S_T / S_0)``: the cosine expansion and the FFT grid represent the density there and take it as zero outside.
The interval must hold all but a negligible probability, or the prices lose the mass left outside, and it should be no
wider than that, since the number of terms (or grid points) needed for an accuracy grows with its width. The usual rule
of the COS method, ``c_1 \pm L \sqrt{c_2 + \sqrt{c_4}}`` from the cumulants with ``L = 10`` (Fang and Oosterlee, 2008),
is a heuristic: it does not bound the mass outside, it is symmetric even for skewed models, and `L` needs tuning for
heavy tails. The package computes the range from the characteristic function instead, with a Chernoff bound on each
tail, so these methods have no range parameter.

### Chernoff bounds

Markov's inequality applied to ``e^{s X}``, for any ``s > 0``, bounds the upper tail:

```math
P(X - m \geq t) \leq E\left[e^{s (X - m)}\right] e^{-s t} = e^{\kappa(s) - s t},
```

where ``m`` is the drift of the log-return and ``\kappa(s) = \log E[e^{s (X - m)}]`` its cumulant generating function,
the characteristic exponent at an imaginary argument (`characteristic_exponent_i(s, process, T)`, see
[Adding a model](@ref)). Setting the bound equal to a tolerance ``\varepsilon``, the probability beyond

```math
t(s) = \frac{\kappa(s) - \log \varepsilon}{s}
```

is at most ``\varepsilon``, whatever ``s``. The range uses the tightest of these bounds, ``b = m + \min_s t(s)``, the
point where the Legendre transform of ``\kappa`` (the rate function of Cramér's theorem on large deviations) reaches
``-\log \varepsilon``. The lower end is the same bound for ``-X``, with ``\kappa(-s)``: a skewed model gets a wider
range on the side of its heavier tail.

In Black and Scholes ``\kappa(s) = \sigma^2 T s^2 / 2``, so the minimum is at ``s^* = \sqrt{2 \log(1/\varepsilon) /
(\sigma^2 T)}`` and the half-width is ``\sigma \sqrt{2 T \log(1/\varepsilon)}``, about ``8 \sigma \sqrt{T}`` for
``\varepsilon = 10^{-14}``: the number of standard deviations follows from the tolerance instead of being chosen by
hand.

```@example methods
model = BlackScholesProcess(σ)
f = density(model, und, zero_rate, CosDensityMethod(), T)
(f.b - f.a) / 2, σ * sqrt(2 * T * log(1e14))
```

Heavier tails make ``\kappa`` grow faster, which moves the minimum to a smaller ``s`` and a larger distance. In Kou,
Variance Gamma, NIG and Heston ``E[e^{s X}]`` is finite only below a bound on ``s`` (`exponential_moment_bound`: the
rates of the exponential jumps for Kou, the zero of the argument of the logarithm or of the square root for Variance
Gamma and NIG, the moment explosion before the maturity for Heston), where ``\kappa`` and ``t`` become infinite. The
minimum is then close to the bound; if it is not reached before it, the range uses an ``s`` just below the bound, which
still gives a valid, wider, range.

![Chernoff bound of the lower tail as a function of s, for six models](assets/figures/chernoff-light.svg)![Chernoff bound of the lower tail as a function of s, for six models](assets/figures/chernoff-dark.svg)

The tolerance is ``\varepsilon = 10^{-14}`` on each side in Float64, scaled by the machine epsilon in other types. It is
that small because the error of a price is the mass outside times the payoff (the COS methods expand the put, bounded by
the strike: the call would need the right tail under the share measure, which this range does not cover), and the
derivatives weight the tail with the scores, so that the second derivative in ``\sigma`` errs by about
``2500 \varepsilon``. `CosMethod` differentiates its range: the optimum ``s^*`` of each tail is a constant and the end
``t(s^*)`` follows the parameters, which is the exact derivative of the bound since ``t'(s^*) = 0``. With a constant
range the derivatives would be those of a series whose range does not follow the parameters: once the series has not
converged, they are not the derivatives of the price (#64). The densities keep a constant range.

### Finding the minimum

The derivative of ``t`` is

```math
t'(s) = \frac{g(s) - L}{s^2}, \qquad g(s) = s \kappa'(s) - \kappa(s), \qquad L = -\log \varepsilon,
```

and ``g'(s) = s \kappa''(s) > 0`` since ``\kappa`` is convex: ``g`` crosses ``L`` once, so ``t`` has a single minimum, at
the root of ``g(s) = L``, where ``t(s^*) = \kappa'(s^*)``. One evaluation of ``\kappa`` at the complex point
``s + i h`` gives both ``\kappa(s)`` (the real part) and ``\kappa'(s)`` (the imaginary part over ``h``), hence ``g``. The
search starts from ``s = 1`` and from the Gaussian guess ``s \sqrt{L / g(s)}``, exact in Black and Scholes, brackets the
root without reaching the moment bound, and solves ``g(s) = L`` with Brent's method in logarithmic coordinates, in which
``g`` is close to a line both for Gaussian tails and near the moment bound.

The minimum is flat: an error ``\delta`` in ``s`` changes ``t`` by ``O(\delta^2)``, so ``s`` to a relative
``\sqrt{\epsilon}`` gives the ends of the range to about the machine epsilon, and since every ``s`` gives a valid bound,
an inexact search can only widen the range, never narrow it. Both tails take 4 to 26 evaluations of the characteristic
exponent, a few microseconds, against about 110 for a bisection. The tolerance of the
[Carr-Madan methods](#Parameters-from-a-tolerance) uses the same search for its aliasing bound.

## Parameters from a tolerance

How each method reads a tolerance, in words and with examples. The bounds, their proofs and what is only an estimate are in
[Error control](error_control.md).

### LewisMethod

`LewisMethod(ε)` chooses the half-width `A` and the number of nodes `N` at pricing time, for the model, the maturity and
the strikes of the payoff, so that the error of the prices is below `ε`. The rule is the trapezoidal one on `N` equally
spaced nodes of `[-A, A]`, and it has two errors, each set by the characteristic function `φ` of the log-price:

- **Truncation, `A`:** the integrand beyond `A` is dropped. Its modulus is `|φ(v - i/2)|`, the characteristic function on
  the line `Im(u) = 1/2`, times the Lewis weights (`1 / (1/4 + v²)` for vanilla options). How fast it decays in `v` is how
  smooth the density of the log-price is: like `exp(-σ² T v² / 2)` with a diffusion, only like a power of `v` for
  Variance Gamma, exponentially for Heston, slowly when the variance is small. The tail beyond `A` is integrated
  numerically at the parameters of the model (a quadrature in `log v` on `[1e-3, 1e6]`, an estimate rather than a
  rigorous bound), and `A` is the smallest half-width whose tail is below `ε / 2`.
- **Aliasing, the step `h = 2A / (N - 1)`:** by Poisson's formula the rule adds copies of the price function at
  log-strike distances that are multiples of `2π / h`. For vanilla options they are bounded in closed form, without the
  model (prices are below the forward and the discounted strike); for binaries one side needs a
  [Chernoff bound](#Chernoff-bounds), which uses `φ` on the imaginary axis, i.e. the exponential moments `E[exp(p X_T)]`.
  Each side gets `ε / 4`. The weights are trapezoidal, as in the Carr-Madan methods: on an integrand that has decayed at
  `±A` the trapezoidal rule converges geometrically, and Simpson's would add copies at half the period.

On these Black–Scholes smiles the error is about half of `ε`, with some hundreds of nodes instead of the
`LewisMethod(600.0, 20000)` of the examples:

```@example methods
model = BlackScholesProcess(σ)
smile = EuropeanOptionSmile(T, collect(50.0:5.0:200.0), fill(true, 31))
lewis = LewisMethod(1e-9)
FinancialFFT.quadrature_grid(lewis.grid, lewis, model, und, zero_rate, smile), maximum(abs.(pricer(model, und, zero_rate, lewis, smile) .- blsprice.(S0, smile.K, r, T, σ, d)))
```

### CosMethod

`CosMethod(ε)` chooses the number of terms `N` and the tail probabilities of the [truncation range](#Truncation-range), so
that the error of the prices is below `ε`. It has two errors, both set by the characteristic function `φ`:

- **Series truncation, `N`:** the term `k` of the cosine series is `|φ(u_k)|`, at the frequency `u_k = k π / (b - a)`,
  times the cosine coefficient of the put, which decays like `1 / u²` (like `1 / u` for a binary, whose payoff jumps).
  The sum of the terms beyond `N` is estimated by the integral of an envelope of that product beyond `u_N`, at the
  parameters of the model, and gets `ε / 2`. A wide range asks for more terms at the same decay of `φ`: on Kou with
  rare up jumps the range grows to about `L / λ₊`, and a fixed `N` that was accurate at the start of a calibration is not
  at its end.
- **Range:** the coefficients are computed with `φ`, the transform of the whole density, so the mass outside `[a, b]`
  enters every term. The series then prices exactly a periodic extension of the put, which mirrors a path outside back into
  the range. Such a path costs the difference of the two payoffs, not the strike:
    - above the range nothing is lost until the mirror image reaches the strike, at `2b - log(K / S_0)`: `b` only has to be halfway between the
      highest strike and the end of the tail. Beyond, the cost grows from zero;
    - below the range, a path at `a - t` is priced as one at `a + t`, which costs at most ``2 S_0 e^a \sinh t``: little, since `S_0 e^a` is
      already a low price. For a binary the lower end is as the upper one.

  Markov's inequality on these costs, as for the [truncation range](#Truncation-range), gives the ends where they are `ε / 4` each, for any model.
  That takes 15-35% fewer terms than a range outside which every path costs the strike.

On the same smiles:

```@example methods
cosm = CosMethod(1e-9)
last(FinancialFFT.cos_range_and_terms(cosm.grid, model, und, zero_rate, smile)), maximum(abs.(pricer(model, und, zero_rate, cosm, smile) .- blsprice.(S0, smile.K, r, T, σ, d)))
```

#### One range per strike

The payoff depends on `y = log(S_T / K)`, whose density is that of `log(S_T / S_0)` moved by `log(S_0 / K)`. The range moves
with it: `[a_K, b_K] = [a + log(S_0 / K), b + log(S_0 / K)]`, of the same width `W = b - a` for every strike. So the strikes
share the frequencies `u_k = k π / W`, and also the cosine coefficients of the density: with `m` the drift,

```math
g_k = \frac{2}{W}\,\mathrm{Re}\left[\varphi(u_k)\,e^{i u_k (m - a)}\right], \qquad g_0 = \frac{1}{W},
```

since the density starts at the same distance from the beginning of its range. The strike enters through the payoff alone. The
put pays from `a_K` to the strike, a length `l = -a_K`, and its integral against the cosine `k ≥ 1` is

```math
\int_0^l \left(1 - e^{z - l}\right) \cos(u_k z)\, dz = \frac{e^{-l} - \cos(u_k l) + \sin(u_k l) / u_k}{1 + u_k^2}.
```

The first part gives a sum common to all the strikes, the other two a cosine series in `l` with common coefficients, summed
as in [Summing the series of a smile](@ref). A strike below its range (`l ≤ 0`) has a put of zero, one above it (`l ≥ W`) a put
that pays on the whole range, and the price is continuous between the cases.

With one range for the whole smile, wide enough for every strike, the width grew by `log(K_max / K_min)`, and `N` with it: up
to three times the terms at short maturities, where that spread is many standard deviations.

#### Accuracy of the derivatives

A price accurate to `ε` does not have a gradient accurate to `ε`. Differentiating the term `k` of the series brings down a
factor of about its frequency `u_k`, so the terms beyond `N`, small in the price, weigh more in its derivatives: on the
models of the package, at maturities from 0.01 to 5 years, the relative derivatives `θ ∂V/∂θ` of `CosMethod(ε)` err by
0.3 to 55 times `ε`. The range is not the main reason: it follows the parameters (its derivatives are part of those of the
price), and its tails add at most about `7 ε`.

With `gradient_tolerance`, `N` covers the first derivatives too. A term is weighted by `u + 2 |ψ(u)|`, where `ψ` is the
characteristic exponent: `u` is the derivative of the phase (the spot, the ends of the range), `2 |ψ|` the size of the
derivative of `φ` in a parameter (exact for `σ` in Black–Scholes). The tolerance is on `θ ∂V/∂θ`, the change of the price
for a relative change of the spot, a rate or a parameter of the model, so it is in units of the price; the error of
`∂V/∂θ` is that over `|θ|`. On a Heston smile, the largest error of these derivatives, in units of `ε`:

```@example methods
using ForwardDiff

θ = [S0, 0.3, 0.2, 1.5, -0.7, 0.04]
heston(x) = HestonProcess(x[2], x[3], 0.0, x[4], x[5], x[6])
relative_derivatives(method) = ForwardDiff.jacobian(zeros(6)) do z
    x = θ .* exp.(z)
    pricer(heston(x), Underlying(x[1], d), zero_rate, method, smile)
end
reference = relative_derivatives(CosMethod(2^12))
map((CosMethod(1e-6), CosMethod(1e-6; gradient_tolerance = 1e-6))) do method
    fixed = FinancialFFT.cos_fixed_method(method, heston(θ), und, zero_rate, smile)
    (N = fixed.grid.N, gradient_error = maximum(abs.(relative_derivatives(method) .- reference)) / 1e-6)
end
```

This is an estimate, as the one of the price series, not a certificate, and second derivatives lose one more factor `u`.
Where `φ` decays slowly (Variance Gamma at a short maturity) the series of the price may converge and the one of its
derivatives not: `gradient_tolerance` then throws an `ArgumentError`.

### Carr-Madan methods

`CarrMadanMethod(ε)` and `CarrMadanLewisMethod(ε)` choose `A` and `Npow` at pricing time, for the model and the strikes
of the payoff (an option or a smile), so that the error of the prices is below `ε`. They bound the three errors of the
FFT methods:

- **Interpolation and truncation:** the FFT samples the integral up to the frequency `A` on a strike grid of step
  `π / A`, and the six-point Lagrange interpolation errs on a frequency `v` by at most `L₆ (π v / A)⁶`. Weighting the
  modulus of the integrand with this error (with a cap, and with 1 beyond `A`) gives a bound decreasing in `A`, solved for `A`.
- **Aliasing:** the result is periodic in the log-strike, with period `2b`, twice the half-width `b = π 2^Npow / A` of
  the strike grid: the trapezoidal rule adds copies of the damped price at `±2b`, so `2b` must reach the distance at which
  the damped price is below `ε`. (Simpson's weights, used up to 0.9.0, also added copies at `±b`, which needed one more
  power of two for the same accuracy.) It is a closed form on one side, and on the other, where the price can have a heavy tail, a [Chernoff bound](#Chernoff-bounds) minimised
  as for the range of `CosMethod`.

`2^Npow` is the smallest power of two with both, and the spare nodes go to `A`. The bounds are model-free apart from the
characteristic function, and their error is typically a tenth to a third of `ε`:

```@example methods
maximum(abs.(pricer(model, und, zero_rate, CarrMadanMethod(1e-8), smile) .- blsprice.(S0, smile.K, r, T, σ, d)))
```

### Control variate

[`ControlVariate`](@ref)`(method)` prices the model and Black–Scholes with the same method on the same nodes, and adds their difference to the closed
formula. It works with every method, since they are all linear in the characteristic function, and it saves nodes with the methods that
rebuild the price as a function of the log-strike, `LewisMethod` and the Carr-Madan ones:

- **Why it helps them:** the step of the quadrature is `2π / L`, where `L` is the distance at which the function of the log-strike `k` has decayed.
  In the Lewis formula it decays like ``e^{-|k|/2}`` however narrow the law of the log-return is: that comes from the payoff, not from the model. It is the
  same for Black–Scholes, so it cancels, and the difference decays like the tails of the two laws.
- **Why it does not help `CosMethod`:** COS expands the density and integrates the payoff exactly. Its range is already that of the
  law, and the difference of two densities lives on the same range.
- **The nodes of a tolerance:** the truncation as for `LewisMethod(ε)`, and `L` from the [Chernoff bounds](#Chernoff-bounds) of the call and the put,
  the best of a grid of exponents. They need the largest finite moments of the model, `exponential_moment_bound`. For a
  model that does not declare them `LewisMethod(ε)` keeps its own step, safe for every model.

The number of evaluations of the characteristic function, for a smile of Heston:

```@example methods
heston_model = HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04)
smile = EuropeanOptionSmile(1.0, collect(70.0:10.0:140.0), fill(true, 8))
exact = pricer(heston_model, und, zero_rate, LewisMethod(600.0, 20001), smile)
sized(method) = FinancialFFT.fixed_method(Float64, method, heston_model, und, zero_rate, smile)
[(; ε, lewis = (sized(LewisMethod(ε)).grid.N + 1) ÷ 2, cos = sized(CosMethod(ε)).grid.N, control_variate = (sized(ControlVariate(LewisMethod(ε))).method.grid.N + 1) ÷ 2, error = maximum(abs.(pricer(heston_model, und, zero_rate, ControlVariate(LewisMethod(ε)), smile) .- exact))) for ε in (1e-2, 1e-4, 1e-6)]
```

The tolerance is that of the prices. Their derivatives err more, as with the other methods: ask for a smaller `ε` when they matter.

Fewer evaluations are not always a faster price. Choosing the nodes costs several prices, so a one-off price is usually slower than with `CosMethod(ε)`: 1.3 to 2.3
times for Heston, Merton and Variance Gamma. It is about even, or a little faster, only where COS needs hundreds of terms (Kou at a maturity of 0.1).
A [plan](#Many-prices-of-one-model) chooses them once, for each maturity. With it the control variate can be faster than `CosMethod(ε)` for the models whose COS needs many terms, such as Heston, or Variance Gamma at short maturities, and stays slower where COS needs about 20 (Merton, Variance Gamma at long maturities).

The parameters of all these methods are constants for differentiation. Choosing them costs about one price, at every
price: when the same strikes are priced many times (a calibration), a [plan](#Many-prices-of-one-model) chooses them once. The bounds do not cover the rounding: `ε` must stay above the floating-point floor of the
formula (about `eps() * max(S0, K)` for Lewis).

## Many prices of one model

A calibration prices the same smiles again and again while the parameters move. Part of that work is the same every
time, and a plan keeps it. `init` builds the plan before any payoff is known, `solve` prices with it, and the result is
the price of [`pricer`](@ref):

```@example methods
levy, grid = KouProcess(σ, 0.5, 0.4, 10.0, 15.0), LewisMethod(400.0, 8001)
smile_at(t) = EuropeanOptionSmile(t, [90.0, 100.0, 110.0], [false, true, true])
plan = init(grid, levy, und, zero_rate)
solve(plan, smile_at(0.5)) == pricer(levy, und, zero_rate, grid, smile_at(0.5))
```

`with_model(plan, model)` gives the plan for other parameters, in any number type, so a gradient goes through it with
every back-end; `with_market(plan, underlying, zero_rate)` gives it for another market:

```@example methods
using ForwardDiff

smile_value(p) = sum(solve(with_model(plan, KouProcess(p[1], p[2], 0.4, 10.0, 15.0)), smile_at(1.0)))
ForwardDiff.gradient(smile_value, [σ, 0.5])
```

What a plan keeps depends on the method:

- **A given grid** (`LewisMethod(A, N)`, `CarrMadanMethod(A, Npow)`, `CarrMadanLewisMethod(A, Npow)`): the nodes, the FFT
  plans, and the characteristic exponent of a Lévy model. That exponent is `T` times the one at a maturity of 1, so all
  the maturities share one evaluation. Nine smiles of 13 strikes are priced 1.3 to 2.7 times faster, their gradients 1.4 to 2.6 times. In
  Heston the exponent is not linear in `T`, but its square root, and at most frequencies its logarithm, do not depend on `T`: a plan keeps them, and the nine
  smiles are priced 1.6 to 2.8 times faster, their gradients 1.2 to 1.8 times.
- **A tolerance** (`LewisMethod(ε)`, `CosMethod(ε)`, …): the size chosen for each smile, at the first price. Choosing it
  costs more than the price itself for `CarrMadanMethod(ε)`, so the later prices are 8 to 17 times faster there and 2 to
  2.9 times for `CosMethod(1e-6)`, in Kou, NIG, Merton and Heston. Variance Gamma needs so many terms that the choice hardly counts.
  `CosMethod(ε)` also starts the search of its range from the one of the first price.
- `CosMethod(N)` and the density methods keep nothing: their range, and so their frequencies, change with the maturity.

A size is chosen for the parameters of the first price. Where the parameters have moved far since, as at the end of a calibration,
`FinancialMonteCarlo.widen!(plan, payoff)` checks it, makes it larger if it no longer meets the tolerance, and returns
whether it did:

```@example methods
tolerance_plan = init(CosMethod(1e-6), levy, und, zero_rate)
solve(tolerance_plan, smile_at(1.0))
calm = with_model(tolerance_plan, KouProcess(0.05, 0.5, 0.4, 10.0, 15.0))
FinancialMonteCarlo.widen!(calm, smile_at(1.0)), FinancialMonteCarlo.widen!(calm, smile_at(1.0))
```

## Floating-point types

Prices have the floating-point type of the model, the rates and the payoff: the grids, the truncation ranges and the parameters of the method (`A`, `α`, given in Float64 in the examples) are converted to it, so Float32 inputs give Float32 prices and BigFloat inputs BigFloat prices. FFTW transforms Float32 and Float64 only: in other types (BigFloat, DoubleFloats, …) the FFT methods use [FFTA.jl](https://github.com/dannys4/FFTA.jl), slower than FFTW but in their precision, and DualNumbers, HyperDualNumbers, TaylorSeries, ForwardDiff and Zygote differentiate them in these types too. The truncation range of the COS methods comes from a tail probability of `1e-14` in Float64, scaled by the machine epsilon in other types: in BigFloat the range is wider, so reaching its precision needs a larger `N` (and `M` for `CosDensityMethod`).

```julia
setprecision(BigFloat, 128) do
    model = BlackScholesProcess(BigFloat(0.2))
    pricer(model, Underlying(BigFloat(100), BigFloat(0.01)), ZeroRate(BigFloat(0.02)), CosMethod(2^10), EuropeanOption(BigFloat(1), BigFloat(100)))
end
```

## Densities

[`density`](@ref) returns the density of the log-return `log(S_T / S_0)`, for estimators that need it without a closed
formula, such as the likelihood ratio method or Vibrato. Like `pricer`, it dispatches on the method:

| Method | Density | Range | Cost |
|:--|:--|:--|:--|
| [`FFTDensityInverter`](@ref) | one complex-to-real FFT on `2^N` points (the characteristic function on `2^(N-1) + 1` frequencies), cubic interpolation between them | the range of `CosMethod`, from the model | an FFT to set up, about 30 ns a point |
| [`CosDensityMethod`](@ref) | cosine expansion on `N + 1` terms | the range of `CosMethod`, from the model | `N` exponents to set up, about 300 ns a point (`N = 128`) |

The setup runs once, then the density is evaluated at any number of points: `f(y)` at a point, on the CPU, and
[`FinancialFFT.density_values`](@ref)`(f, y)` at an array of points, on the GPU too. It does not depend on `S_0`, so the
density of `log(S_T)` given `S_t` is `f(x - log(S_t))`; outside its range `[f.a, f.b]` it is zero.

```@example methods
f = density(model, Underlying(BigFloat(100), BigFloat(0.01)), zero_rate, FFTDensityInverter(), T)
f(0.1), f.a, f.b
```

![Densities of the log-return of six models](assets/figures/densities-light.svg)![Densities of the log-return of six models](assets/figures/densities-dark.svg)

The density is generic in the number type of the model, so its scores, the weights of the likelihood ratio method,
come from automatic differentiation of `log(f(y))`; the range is a constant for differentiation:

```@example methods
using ForwardDiff

merton(s) = MertonProcess(s, 5.0, 0.03, 0.02)
score(y) = ForwardDiff.derivative(s -> log(density(merton(s), und, zero_rate, FFTDensityInverter(), T)(y)), σ)
score(0.1)
```

![Scores of the volatility](assets/figures/scores-light.svg)![Scores of the volatility](assets/figures/scores-dark.svg)

- `FFTDensityInverter` is the one to use for many evaluations, e.g. one per path of a simulation: its interpolation is a
  gather of four values. Its error is of order `dx⁴` (about `1e-13` with the default `N = 14` in Black and Scholes),
  and the grid narrows with the horizon, so short steps keep their resolution. Every AD back-end differentiates it, Zygote
  included, on the CPU and on the GPU.
- `CosDensityMethod` converges exponentially on smooth densities, and is the more accurate of the two there; it
  struggles where the density is not smooth, as Variance Gamma over a short step, whose density has a cusp at its mode
  (with 512 terms 3% of the maximum off at the cusp and 2e-3 away from it, against 3e-4 and below 1e-7 for
  `FFTDensityInverter(16)`).

All errors are absolute: far in the tails, where the density is close to the floor of the machine epsilon, the relative
error, which is the one of a score, grows.
