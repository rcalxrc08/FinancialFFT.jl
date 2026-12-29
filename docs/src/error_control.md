```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Theory</span> From a price tolerance to a grid</p>
```

# Error control

How the package turns a price tolerance ``\varepsilon`` into the parameters of a method: every bound, with its proof or
the reason why it is only an estimate. The guide is [Parameters from a tolerance](@ref); this page is the mathematics
behind it. The identities and the constants are checked numerically when the page is built.

```@raw html
</div>
```

## Notation and error budget

Let ``X = \log(S_T / S_0)``, ``D = e^{-r T}``, ``F_0 = S_0 e^{-d T}`` the discounted forward, and ``\psi_T(z)`` the
characteristic exponent at the maturity ``T`` (`characteristic_exponent_i(z, model, T)`). Then

```math
X = m + L_T, \qquad E\left[e^{z L_T}\right] = e^{\psi_T(z)}, \qquad m = (r - d) T - \psi_T(1), \qquad
\varphi(z) = E\left[e^{z X}\right] = e^{z m + \psi_T(z)},
```

for every ``z`` whose real part is in the strip where the moment is finite. ``k = \log(K / S_0)`` is the log-strike.
With rate and dividend curves, ``r T`` and ``d T`` are their integrals.

The same split, with bounds from the moments of the model, is in Lee (2004) for the Fourier transform methods; Junike and Pankrashkin
(2022) derive a range for COS from Markov's inequality ([References](references.md#Fourier-pricing)).

A method makes two or three errors that come from different sources. Each gets a part of ``\varepsilon``:

| Method | Decay in frequency, ``\varepsilon / 2`` | Extent in log-price, ``\varepsilon / 4`` a side |
|:--|:--|:--|
| `LewisMethod(ε)` | truncation at ``A`` | aliasing, from the step ``h`` |
| `CarrMadanMethod(ε)`, `CarrMadanLewisMethod(ε)` | truncation at ``A`` | aliasing, from the period ``2 b`` |
| `CosMethod(ε)` | series beyond the term ``N`` | range ``[a, b]`` |
| `ControlVariate(method)` | as the method, on two models | as the method, on time values |

The first column depends on how fast ``|\varphi|`` decays, i.e. on the smoothness of the law, the second on its tails,
i.e. on its moments. The number of evaluations of ``\psi_T`` is of the order of the product of the two scales:
``A L / 2 \pi`` nodes for Lewis, ``A b / \pi`` for Carr–Madan, ``u^* (b - a) / \pi`` terms for COS.

The chosen parameters are constants for differentiation, except the range ``[a, b]`` of `CosMethod`
([Derivatives of the range](@ref)).

## Tails of the log-return

### The optimal exponential bound

For a side ``\pm`` let ``\kappa(s) = \psi_T(\pm s)``, finite for ``0 < s < B``. By Markov's inequality, for every such
``s`` and ``L = -\log \delta``,

```math
P\left(\pm (X - m) \geq t(s)\right) \leq \delta, \qquad t(s) = \frac{\kappa(s) + L}{s}.
```

**There is one minimum.** ``t'(s) = (g(s) - L) / s^2`` with ``g(s) = s \kappa'(s) - \kappa(s)``. ``\kappa`` is convex, being
the logarithm of a moment generating function, so ``g'(s) = s \kappa''(s) > 0``, and ``g(0) = 0``. Then ``g`` crosses ``L``
at most once, from below. At the root ``s^*``,

```math
t(s^*) = \kappa'(s^*), \qquad t''(s^*) = \frac{\kappa''(s^*)}{s^*}.
```

The search starts from ``s = 1``: where the root is below it (long maturities, large volatilities) it keeps ``s = 1``.
If there is no root below ``B``, ``t`` decreases up to ``B``, and the search stops at ``B (1 - \sqrt{\epsilon})``, with
``\epsilon`` the machine epsilon.

**An inexact ``s`` is safe.** Every admissible ``s`` gives a valid bound, and ``t(s^* + \delta_s) - t(s^*) \approx
\kappa''(s^*) \delta_s^2 / 2 s^*``. With ``s`` to a relative ``\sqrt{\epsilon}`` the end is accurate to about ``\epsilon``, and
it errs on the side of a wider range.

**One evaluation gives ``g``.** ``\kappa`` is real on the real axis, so

```math
\kappa(s + i h) = \left[\kappa(s) - \tfrac{h^2}{2} \kappa''(s)\right] + i h \left[\kappa'(s) - \tfrac{h^2}{6} \kappa'''(s)\right] + O(h^4),
```

and with ``h = \sqrt{\epsilon(s)}``, the square root of the spacing of the floating-point numbers at ``s``, both ``\kappa``
and ``\kappa'`` have an error of the order of ``\epsilon``, with no difference of close numbers.

**The search** solves ``\log(g(s) / L) = 0`` with Brent's method in ``\xi = \log(s / (B - s))``, or ``\xi = \log s`` for
``B = \infty``. The first guess is ``s \sqrt{L / g(s)}``, exact where ``\kappa`` is quadratic. The two logarithms make the
function close to a line in both extreme cases: ``g \propto s^2`` for a Gaussian law, and ``g \propto (B - s)^{-q}`` near a
pole.

### Where the moments end

The bound ``B`` of each side (`exponential_moment_bound`), for ``E[e^{\pm s X}]``:

| Model | Condition at ``z = \pm s`` | ``B`` |
|:--|:--|:--|
| Black–Scholes, Merton | none | ``\infty`` |
| Kou | the rate of the exponential jumps | ``\lambda_\pm`` |
| Variance Gamma | ``1 - \theta \kappa z - \tfrac12 \sigma^2 \kappa z^2 > 0`` | the root on that side |
| Normal Inverse Gaussian | ``1 - 2 \theta \kappa z - \sigma^2 \kappa z^2 > 0`` | the root on that side |
| Heston | ``\tau(z) > T`` | solves ``\tau(\pm B) = T`` |

``\tau(z)`` is the time at which ``E[e^{z X_t}]`` explodes (Andersen and Piterbarg, 2007), the first zero in ``t`` of
``\cosh(\gamma t / 2) + \beta \sinh(\gamma t / 2) / \gamma``. With the parameters of Heston, ``\sigma`` the volatility of the
variance ``\bar\kappa = \kappa + \lambda``, and ``z`` outside ``[0, 1]``, where the moment is at most a power of the forward,

```math
\beta = \bar\kappa - \rho \sigma z, \qquad \gamma^2 = \beta^2 + \sigma^2 (z - z^2), \qquad
\frac{1}{\tau(z)} = \begin{cases}
\dfrac{\gamma}{\log \frac{\beta - \gamma}{\beta + \gamma}} & \gamma^2 \geq 0,\ \beta < 0, \\[2ex]
\dfrac{|\gamma|}{2 \operatorname{atan2}(|\gamma|, -\beta)} & \gamma^2 < 0, \\[2ex]
0 & \text{otherwise.}
\end{cases}
```

The rate ``1 / \tau`` is continuous and finite, so ``T / \tau(\pm s) - 1`` has a sign change that Brent's method can bracket. The
root is moved to the side where the moment is finite.

### Derivatives of the range

The end of the range is ``m \pm t(s^*(\theta); \theta)`` in a parameter ``\theta``. Since ``\partial_s t = 0`` at ``s^*``,

```math
\frac{d t}{d \theta} = \partial_\theta t = \frac{\partial_\theta \kappa(s^*)}{s^*}, \qquad
\frac{d^2 t}{d \theta^2} = \partial^2_{\theta \theta} t - \frac{\left(\partial_s \partial_\theta t\right)^2}{\partial^2_{s s} t}.
```

So ``s^*`` is a constant for a first derivative. For a second one the package gives it one Newton step on ``g(s; \theta) = L``,
whose value is zero and whose derivative is that of the implicit function, ``ds^* = -\partial_\theta g / g'(s^*)``.

`CosMethod` differentiates its range: the derivatives are then those of the price as computed, whatever the number of
terms. The densities keep a constant range.

## Tail of a frequency integral

The truncation errors have the form

```math
E(A) = \frac{c}{\pi} \int_A^\infty q(v)\, dv, \qquad q(v) = |\varphi(\sigma + i v)|\, w(v),
```

with ``w`` the weight that the payoff gives to a frequency. ``q`` is known only through ``\psi_T``, and may decay like a
Gaussian, an exponential or a power. In ``v = e^x`` all of them are resolved by the same nodes: the package uses the
trapezoidal rule on 2048 equally spaced points ``x_i`` of ``[\log 10^{-3}, \log 10^6]``,

```math
E(e^{x_j}) \approx \frac{c\, \delta}{\pi} \sum_{i \geq j} e^{x_i} q(e^{x_i}), \qquad \delta = \frac{\log 10^9}{2047} \approx 0.0101,
```

and takes the smallest node whose sum is at most ``\varepsilon / 2``. The sum runs from ``10^6`` downwards and stops there,
so it evaluates ``\psi_T`` where the integrand is alive and seldom elsewhere. If the last node alone exceeds the tolerance,
the method throws an `ArgumentError`.

This is a quadrature of a bound, not a bound itself: what lies beyond ``10^6``, and the error of the rule, are not
included.

## Trapezoidal rule on the Lewis line

With ``\varphi`` on the line ``\operatorname{Re} z = 1/2``, the call is

```math
C(k) = F_0 - S_0 e^{k / 2} G(k), \qquad
G(k) = \frac{D}{\pi} \int_0^\infty \operatorname{Re}\left[e^{-i v k} \frac{\varphi(\frac12 + i v)}{\frac14 + v^2}\right] dv ,
```

that is ``G(k) = e^{-k / 2} (F_0 - C(k)) / S_0``. `LewisMethod(ε)` computes the integral with the trapezoidal rule of step
``h`` on ``[-A, A]``.

**Truncation.** The error is at most ``E(A)`` with ``c = \sqrt{S_0 K} D``, ``\sigma = \frac12`` and
``w(v) = 1 / (\frac14 + v^2)``. The largest strike covers a smile. For a binary ``w(v) = 1 / \sqrt{\frac14 + v^2}`` and
``c = \sqrt{S_0 / K} D``, with the smallest strike.

**Aliasing.** By Poisson's summation formula, the rule of step ``h`` on the whole line gives ``\sum_j G(k + j L)``, with ``L =
2 \pi / h``. The error of the call is then exactly

```math
C_h(k) - C(k) = -\sum_{j \neq 0} e^{-j L / 2} \left(F_0 - C(k + j L)\right).
```

Prices are bounded without a model: ``0 \leq F_0 - C(k') \leq \min(F_0, S_0 e^{k'} D)``. For ``j > 0`` the term is at most
``F_0 e^{-j L / 2}``. For ``j < 0`` it is at most ``e^{|j| L / 2} K e^{-|j| L} D = K D e^{-|j| L / 2}``. Each side is a geometric
series, below twice its first term when ``e^{-L / 2} \leq \frac12``, so both are below ``\varepsilon / 4`` for

```math
L = 2 \log \frac{8 \max(F_0, K D)}{\varepsilon}.
```

A check of the identity in Black–Scholes, with a step far too long:

```@example error_control
using FinancialFFT, FinancialMonteCarlo, FinancialToolbox

S0, K, r, d, T, σ = 100.0, 110.0, 0.02, 0.01, 0.5, 0.2
und, zero_rate, option = Underlying(S0, d), ZeroRate(r), EuropeanOption(T, K)
F0, D = S0 * exp(-d * T), exp(-r * T)
call(K) = blsprice(S0, K, r, T, σ, d)

A, N = 100.0, 383
L = π * (N - 1) / A
error_lewis = pricer(BlackScholesProcess(σ), und, zero_rate, LewisMethod(A, N), option) - call(K)
# F0 - C by parity at low strikes, where the difference would cancel
F0_minus_call(K) = K < F0 ? K * D - blsprice(S0, K, r, T, σ, d, false) : F0 - call(K)
copies = -sum(exp(-j * L / 2) * F0_minus_call(K * exp(j * L)) for j in -5:5 if j != 0)
error_lewis, copies
```

**Binary.** The rule rebuilds ``G(k) = e^{k / 2} D\, P(X > k)``, and the copies err by
``\sum_{j \neq 0} e^{j L / 2} D\, P(X > k + j L)``. On the left, ``D e^{-|j| L / 2}`` at most. On the right the probability needs
a moment. With ``p = s + \frac12``,

```math
e^{L / 2} D\, P(X > k + L) \leq D\, e^{\psi_T(p) - p (k - m) - s L}, \qquad s > 0,
```

which is below ``\varepsilon / 8`` for ``L \geq t(s)``, a function of the same form as above, minimised by the same search.

**Nodes.** ``h = 2 \pi / L``, ``n = \lceil A L / 2 \pi \rceil``, ``N = 2 n + 1`` and the half-width becomes ``n h \geq A``.

## FFT and the sum at the strikes

The Carr–Madan methods take ``N = 2^{N_{pow}}`` nodes ``x_j = j h``, ``h = A / N``, and the trapezoidal rule on the whole line is a sum of waves in the
log-strike,

```math
f(k) = \sum_{|j| < N} c_j\, e^{-i x_j k}, \qquad c_{-j} = \overline{c_j},
```

of period ``2 b = 2 \pi / h``, ``b = \pi N / A``. One FFT gives it on a grid of log-strikes, and the strikes of a market are not on it. Interpolating between the points
adds an error that only a larger ``A`` reduces. A *non-uniform FFT* (Dutt and Rokhlin 1993; Greengard and Lee 2004) needs no interpolation: it computes this sum at any
``k``, up to rounding.

**The sum by a Gaussian.** Let ``\delta = \pi / 2A``, half of the step at which the grid would just hold the frequencies below ``A``, and ``\phi(d) = e^{-a d^2}``. Poisson's formula, for a wave of
frequency ``\theta`` for each step, is

```math
\sum_{l} e^{-i \theta l} \phi(s - l) = e^{-i \theta s} \sum_{n} \hat\phi(\theta - 2 \pi n)\, e^{2 \pi i n s}, \qquad
\hat\phi(\theta) = \sqrt{\pi / a}\; e^{-\theta^2 / 4a}.
```

Only ``n = 0`` matters if ``\hat\phi`` is small beyond ``2 \pi - |\theta|``. With ``\theta_j = x_j \delta`` and ``s = k / \delta``, dividing each coefficient by ``\hat\phi(\theta_j)`` gives

```math
f(k) = \sum_l g_l\, \phi\!\left(\frac{k}{\delta} - l\right) + \text{error}, \qquad g_l = \sum_{|j| < N} \frac{c_j}{\hat\phi(\theta_j)}\, e^{-i \theta_j l},
```

and the ``g_l`` are one FFT of ``4 N`` points, periodic in ``l``: any log-strike is on the grid.

**Its error.** The ``m`` points on each side of the strike are summed and the others left out. The largest ``|\theta_j|`` is ``\pi / 2``, so the two errors, for each ``|c_j|``, are of the order of

```math
\frac{\hat\phi(2 \pi - \theta)}{\hat\phi(\theta)} = e^{-\pi (\pi - \theta) / a} \leq e^{-\pi^2 / 2a}, \qquad \phi(m) = e^{-a m^2} .
```

With ``a = 3 \pi / 4m`` they are ``e^{-2.09 m}`` and ``e^{-2.36 m}``. The package takes ``m = 16`` in `Float64` and ``m = 8`` in `Float32`, below the rounding of the type, and more in `BigFloat`.
The first bound is for the frequency ``A``, where ``c_j`` has already decayed. So `CarrMadanLewisMethod(A, Npow)` gives the prices of `LewisMethod` on the same nodes:

```@example error_control
smile = EuropeanOptionSmile(T, collect(60.0:10.0:160.0), trues(11))
prices(method) = pricer(BlackScholesProcess(σ), Underlying(S0, d), ZeroRate(r), method, smile)
maximum(abs, prices(CarrMadanLewisMethod(60.0, 7)) - prices(LewisMethod(60.0, 2 * 2^7 + 1)))
```

**The weights at a strike.** With ``t`` the distance from the point on the left, ``\phi(t - j) = e^{-a t^2} e^{-a j^2} \left(e^{2 a t}\right)^j``: the sum is a polynomial in ``e^{2 a t}``, whose
coefficients are the values around the strike and constants. Two exponentials for each strike, then Horner's scheme. The cost is ``O(N \log N + m M)`` for ``M`` strikes, against the ``O(N M)`` of
`LewisMethod`.

**Truncation.** The modulus of the integrand beyond ``A``, as for [Lewis](#Tail-of-a-frequency-integral): ``A`` is the smallest frequency whose tail is ``\varepsilon / 2``.

**Aliasing.** The result has period ``2 b`` in the log-strike.

- `CarrMadanLewisMethod(ε)` rebuilds the function ``G`` of the Lewis formula: ``2 b = L``, the same ``L``.
- `CarrMadanMethod(ε)` rebuilds the damped call ``e^{\alpha k} C(k)``, ``\alpha > 0``. The error is
  ``\sum_{j \neq 0} e^{2 \alpha b j} C(k + 2 b j)``. On the left ``C \leq F_0``, and each term is below ``F_0 e^{-2 \alpha b |j|}``. On the
  right, from ``(S_T - K)^+ \leq S_T (S_T / K)^{p - 1}``,

```math
e^{2 \alpha b}\, C(k + 2 b) \leq F_0\, e^{\psi_T(p) - p \psi_T(1) - (p - 1) (k - (r - d) T) - 2 s b}, \qquad p = 1 + \alpha + s,\ s > 0 .
```

The first copy of each side is asked to be at most ``\varepsilon / 8``: twice it covers the further ones. The damping needs
``E[S_T^{1 + \alpha}] < \infty``, so ``\alpha`` is capped at ``(B - 1) / 2``, halfway to the end of the moments.

**Nodes.** ``N`` is the smallest power of two with ``N \geq A b / \pi``, and the spare nodes go to ``A = \pi N / b``, which
reduces the first error.

## Cosine series

For ``Y = \log(S_T / K) = X - k`` let ``v(y) = (1 - e^y)^+`` be the put per unit of strike, ``[a_K, b_K] = [a - k, b - k]``,
``W = b - a`` and ``u_j = j \pi / W``. The method computes

```math
P_N = K D \sum_{j = 0}^{N}{}^{'}\, v_j\, E\left[\cos u_j (Y - a_K)\right], \qquad
v_j = \frac{2}{W} \int_{a_K}^{b_K} v(y) \cos u_j (y - a_K)\, dy,
```

where the prime halves the first term, and the expectation is taken from ``\varphi``, so on the whole law and not on
``[a, b]`` alone.

### Cost of a path outside the range

The coefficients ``v_j`` are summable, so the whole series is ``K D\, E[\tilde v(Y)]``, where ``\tilde v`` is the even extension of
``v`` with period ``2 W``: it *mirrors* a path outside back into the range. The error of the range is then exactly

```math
P_\infty - P = K D\, E\left[\tilde v(Y) - v(Y)\right],
```

with ``\tilde v = v`` on the range. For one option, with a range cut on purpose at a tail probability of ``10^{-2}``, against the
integral of the right-hand side:

```@example error_control
model, wide = BlackScholesProcess(σ), CosMethod(2^10; tail = 1e-2)
a, b, _ = FinancialFFT.cos_range_and_terms(wide.grid, model, und, zero_rate, option)
W, k, m = b - a, log(K / S0), (r - d - σ^2 / 2) * T
mirror(x) = (y = mod(x - a, 2W); a + min(y, 2W - y))
put(x) = max(1 - exp(x - k), 0.0)
gaussian(x) = exp(-(x - m)^2 / (2 * σ^2 * T)) / (σ * sqrt(2π * T))
xs = range(m - 12 * σ * sqrt(T), m + 12 * σ * sqrt(T), length = 200_001)
error_cos = pricer(model, und, zero_rate, wide, option) - call(K)
error_cos, K * D * step(xs) * sum((put(mirror(x)) - put(x)) * gaussian(x) for x in xs)
```

The cost of a path depends on the side:

- **Above, ``X = b + t``.** The put is zero, and its mirror image ``b - t`` pays only below the strike, i.e. for ``X > 2 b - k``. At a
  distance ``t`` beyond that point the cost is at most ``K (1 - e^{-t})``.
- **Below, ``X = a - t``.** The mirror image is ``a + t``, and the two puts differ by at most
  ``S_0 e^{a + t} - S_0 e^{a - t} = 2 S_0 e^a \sinh t``, for every strike.
- **A binary** costs 0 or 1: nothing up to ``2 b - k`` above and down to ``2 a - k`` below.

For a smile, ``K`` in the formulas that follow is its largest strike (for a binary, the smallest one on the lower side).

Markov's inequality holds with a cost ``f`` in the place of an indicator:
``E[f((Z - z)^+)] \leq E[e^{s (Z - z)}]\, \sup_{t > 0} f(t) e^{-s t}``. The two suprema are

```math
\sup_{t > 0} \left(1 - e^{-t}\right) e^{-s t} = \frac{s^s}{(s + 1)^{s + 1}}, \qquad
\sup_{t > 0} \sinh(t)\, e^{-q t} = \frac{(q - 1)^{(q - 1) / 2}}{(q + 1)^{(q + 1) / 2}} \quad (q > 1),
```

at ``e^{-t} = s / (s + 1)`` and ``e^{-2 t} = (q - 1) / (q + 1)``:

```@example error_control
tt = 1e-4:1e-4:20
s, q = 3.0, 2.5
(maximum((1 - exp(-t)) * exp(-s * t) for t in tt), s^s / (s + 1)^(s + 1)), (maximum(sinh(t) * exp(-q * t) for t in tt), (q - 1)^((q - 1) / 2) / (q + 1)^((q + 1) / 2))
```

**The upper end.** Let ``2 b - k = m + x_+``. The cost is at most ``\varepsilon / 4`` for

```math
x_+ = \min_s \frac{1}{s} \left[\psi_T(s) + s \log s - (s + 1) \log(s + 1) - \log \frac{\varepsilon}{4 K D}\right], \qquad
b = m + \min\left(x_+,\ \frac{x_+ + (k - m)}{2}\right).
```

The range has to reach only halfway between the strike and the end of the tail.

**The lower end.** With ``a = m - x_-``, the factor ``e^a`` of the cost adds one to the order of the moment. With ``p = q + 1``,

```math
x_- = \min_{p > 2} \frac{1}{p} \left[\psi_T(1 - p) + \frac{(p - 2) \log(p - 2) - p \log p}{2} - \log \frac{\varepsilon}{8 S_0 D} + m\right].
```

It needs ``E[S_T^{-q}] < \infty`` for some ``q`` well above 1. A model with ``B \leq 7/2`` on that side pays the whole strike for each path:
``P(X \leq a) \leq \varepsilon / (4 K D)``.

The supremum over ``t`` of ``e^{-s t} f(t)`` is log-convex in ``s``, being a supremum of exponentials of lines. Adding its logarithm
to ``\psi_T`` therefore keeps the exponent convex, and [the search](#The-optimal-exponential-bound) finds its only minimum. Here it is run to a
relative 1% in ``s``: the ends are about ``10^{-4}`` wider than the best ones.

**From an end to a probability.** The range is stored as the tail probability ``\delta_\pm`` whose own Chernoff bound ends there,

```math
\log \delta_\pm = \min_s \left[\psi_T(\pm s) - s\, |x_\pm^{\text{end}}|\right] \leq \log 10^{-4},
```

where ``x_\pm^{\text{end}}`` is the distance of the end from ``m``. The range is then ``[a, b]`` as in
[Tails of the log-return](@ref), with its derivatives, and `CosMethod(N; tail = (δ₋, δ₊))` reproduces it.

### Terms beyond N

The integral of the put against a cosine gives, for ``j \geq 1`` and with ``h_K = \min(b_K, 0)`` the end of the part of the range where
the put pays,

```math
|v_j| \leq \frac{1}{W}\, \eta(u_j), \qquad
\eta(u) = \frac{2}{1 + u^2} \left(e^{a_K} + e^{h_K} \sqrt{1 + \frac{1}{u^2}}\right), \qquad
\eta_{\text{binary}}(u) = 2 \min\left(h_K - a_K, \frac{1}{u}\right).
```

``K \eta`` grows with the strike, so the largest one covers a smile. The remainder is a sum of step ``\pi / W``, estimated by its integral:

```math
|P_\infty - P_N| \leq \frac{K D}{W} \sum_{j > N} \eta(u_j) |\varphi(i u_j)| \approx \frac{K D}{\pi} \int_{u_N}^\infty \eta(u) |\varphi(i u)|\, du .
```

The [quadrature above](#Tail-of-a-frequency-integral) finds the ``u^*`` where it is ``\varepsilon / 2``, and ``N = \lceil u^* W / \pi \rceil``, at least 8.

### Tolerance of the derivatives

The derivative of a term in ``\theta`` brings down ``i u`` from its phase, and ``\partial_\theta \psi_T`` from ``\varphi``. In
Black–Scholes ``\psi_T(i u) = -\sigma^2 T u^2 / 2``, and ``\sigma\, \partial_\sigma \psi_T = 2 \psi_T`` exactly. With `gradient_tolerance = ε_g` a term is therefore weighted by

```math
\max\left(1,\ \frac{\varepsilon}{\varepsilon_g} \left(u + 2 |\psi_T(i u)|\right)\right),
```

so that one sum compared with ``\varepsilon / 2`` covers the price and the relative derivatives ``\theta\, \partial_\theta V``. At an end of the
range the same derivative of ``e^{\kappa(s) - s x}`` brings down ``s x`` or ``2 \kappa(s)``, both of the size of ``2 \Lambda`` with
``\Lambda = \log(4 K D / \varepsilon_g)``: the range is computed for ``\min(\varepsilon, \varepsilon_g / 2 \Lambda)``.

## Difference with a reference model

[`ControlVariate`](@ref) applies a method to the difference between the model and Black–Scholes. The volatility of the reference makes the
two characteristic functions equal at the centre of the Lewis line,

```math
\sigma_{\text{ref}}^2 T = -8 \left(\psi_T\left(\tfrac12\right) - \tfrac12 \psi_T(1)\right)
\quad\Longleftrightarrow\quad E\left[\sqrt{S_T}\right] = E_{\text{ref}}\left[\sqrt{S_T}\right],
```

a moment that exists for every model.

**Aliasing.** The two models have the same forward, so in ``C - C_{\text{ref}}`` the intrinsic value cancels and what is left is a difference of
two time values, both positive. In ``k_F = \log(K / F)``, with ``F`` the forward and ``\Psi(z) = \psi_T(z) - z \psi_T(1)``, a time value obeys

```math
E\left[(S_T - K)^+\right] \leq F\, \frac{(p - 1)^{p - 1}}{p^p}\, e^{\Psi(p) - (p - 1) k_F}, \qquad
E\left[(K - S_T)^+\right] \leq F\, \frac{q^q}{(q + 1)^{q + 1}}\, e^{\Psi(-q) + (q + 1) k_F},
```

for every finite moment ``p \geq 1`` and ``-q \leq 0``. On the line ``\operatorname{Re} z = \sigma`` (``\frac12`` for Lewis, ``1 + \alpha`` for
Carr–Madan) the copy at ``k_F + L`` uses ``p = \sigma + s``, the one at ``k_F - L`` uses ``q = s - \sigma``, and with ``e_\pm`` the logarithms of the two
fractions each is below ``\varepsilon / 8`` for

```math
L_+(s) = \frac{\Psi(\sigma + s) + e_+ + \log \frac{8 F_0}{\varepsilon} + (1 - \sigma) k_F}{s} - k_F, \qquad
L_-(s) = \frac{\Psi(\sigma - s) + e_- + \log \frac{8 F_0}{\varepsilon} + (1 - \sigma) k_F}{s} + k_F .
```

At ``p = 1`` and ``q = 0``, the moments that every model has, these are ``2 \log(8 F_0 / \varepsilon)`` and ``2 \log(8 K D / \varepsilon)``:
the ``L`` of the [Lewis line](#Trapezoidal-rule-on-the-Lewis-line). A higher moment can only shorten it. The package takes
the best ``s`` of a grid of four points an octave, since every one is valid, then the larger ``L`` of the two sides, of the two models and
of the extreme strikes. `LewisMethod(ε)` uses only the first two moments for a model that does not declare its
`exponential_moment_bound`.

**Truncation.** Lewis uses ``|\varphi| + |\varphi_{\text{ref}}|``, Carr–Madan ``|\varphi - \varphi_{\text{ref}}|``, with the weights of the method.

**COS gains nothing.** There the frequency step is ``\pi / W``, and ``W`` is the width of the law itself: the difference of two
densities needs the range of the wider one, and its last terms are those of the model with the slower decay.

## Error of the densities

`CosDensityMethod(N, M)` and `FFTDensityInverter(N, M)` take their sizes from the user. Their range has a tail probability of ``10^{-14}`` a side.

- **Periodisation.** The FFT on ``2^N`` points returns ``\sum_j f(y + j W)``, by Poisson's formula, and the cosine series the even
  extension of ``f``: the errors are the values of ``f`` outside the range.
- **Truncation.** ``\frac{1}{\pi} \int_{u_{\max}}^\infty |\varphi(i u)|\, du`` at most, with ``u_{\max} = \pi 2^N / W`` for the FFT and ``N \pi / W`` for the series.
- **Interpolation** of the FFT values by a cubic on four nodes, with ``\delta_y = W / 2^N``:

```math
|f - \Pi_4 f| \leq \frac{3}{128}\, \delta_y^4 \max |f^{(4)}| .
```

- **Simpson's rule** for a price, on ``M`` intervals of ``[a_K, 0]``, of length ``l``: ``\frac{l^5}{180 M^4} \max |(v f)^{(4)}|``. The strike is an
  end of the interval, so the kink of the payoff costs nothing.

Where ``f`` is not smooth (Variance Gamma at a short maturity has a cusp) the last two orders are lost.

## Sizes kept by a plan

A [plan](@ref "Many prices of one model") chooses a size at the first price of a payoff and keeps it. `widen!` compares it with the size required at other parameters: kept
where it *covers* the required one, else replaced by a union that covers both.

| Method | The chosen size covers the required one if | Union |
|:--|:--|:--|
| Lewis | ``A_c \geq A_r`` and ``h_c \leq h_r`` | ``\max(A_c, m A_r)``, ``\min(h_c, h_r / m)`` |
| Carr–Madan | ``A_c \geq A_r`` and ``b_c \geq b_r`` | ``\max A``, ``\max b`` |
| COS | ``\delta_c \leq \delta_r`` on each side and ``N_c \geq \rho N_r`` | ``\min(\delta_c, 7 \delta_r / 8)``, the larger of ``\rho N_c`` and ``m \rho N_r`` |

The margin ``m = 33 / 32``, and the eighth of a tail, are there for the next check: the required sizes follow the parameters, and without them a step at the
rounding of the parameters could ask for more again. An FFT has none, because its next length is twice as long.

The rule of COS needs the terms for a wider range, with

```math
\rho = \max\left(1,\ \max_\pm \frac{\log \delta_{c, \pm}}{\log \delta_{r, \pm}}\right).
```

**Why it is enough.** The highest frequency ``N \pi / W`` must not fall, so ``N`` must grow at least as ``W``. Let ``t_\pm(\Lambda) =
\min_s (\kappa_\pm(s) + \Lambda) / s`` be the end for a tail ``e^{-\Lambda}``. It is a minimum of lines in ``\Lambda``, hence concave and
increasing, and ``t_\pm(0) = \inf_s \kappa_\pm(s) / s = \kappa_\pm'(0) = \pm E[L_T]``, so ``t_+(0) + t_-(0) = 0``. By concavity, for
``\rho \geq 1``,

```math
t_\pm(\Lambda) \geq \frac{1}{\rho} t_\pm(\rho \Lambda) + \left(1 - \frac{1}{\rho}\right) t_\pm(0)
\quad\Longrightarrow\quad W(\rho \Lambda) \leq \rho\, W(\Lambda),
```

and a side whose ratio is below ``\rho`` is shorter still.

**The search of the range** starts from the optimum of the first price: one Newton step on ``\log(g / L)`` in ``\xi`` with the slope kept
there, then secant steps, 2 to 4 evaluations a side instead of about 7. It falls back on the full search when they do not converge.

## Rounding

The bounds do not include the rounding. Lewis subtracts an integral from ``F_0``, and COS works on a put bounded by ``K``: with the machine
epsilon ``\epsilon`` of the number type, no tolerance below about ``\epsilon \max(S_0, K)`` can be reached.

Every bound is computed in the number type of the market and of the model. The constants that stand for "as small as useful" scale with
it: a Float64 constant ``\tau`` becomes ``\tau\, \epsilon / \epsilon_{64}``, so the tail probability ``10^{-14}`` is about ``5 \times 10^{-6}`` in Float32.

An exponential ``e^x`` with ``\operatorname{Re} x < \frac12 \log x_{\min}``, ``x_{\min}`` the smallest normal number, is set to zero: ``-354`` in Float64,
``-43.7`` in Float32. What is dropped is below ``\sqrt{x_{\min}}``, about ``10^{-19}`` in Float32, far under the rounding of a price, and no
kernel reads a subnormal number, which on a CPU costs tens of normal operations.

The recurrences that sum the series are covered in [Series of a smile](@ref).

## Proved and estimated

| Step | Status |
|:--|:--|
| Chernoff ends, for every ``s`` found by the search | proved, for the declared moments |
| Aliasing of Lewis and Carr–Madan | proved, for the declared moments, where each copy is at most half of the one before |
| Cost of the paths outside the COS range | proved, up to the 1% of its searches in ``s`` (about ``10^{-4}`` of the ends) |
| Sum of the Carr–Madan methods at the strikes | proved, below rounding |
| Tail of the frequency integrals (truncation, series) | estimate: a quadrature on ``[10^{-3}, 10^6]`` of a proved bound |
| Sum of the COS terms by an integral | estimate, close where ``\pi / W`` is short against the decay of ``\varphi`` |
| `gradient_tolerance` | estimate: the weight has the size of ``\theta\, \partial_\theta \psi_T``, it does not bound it |
| Rounding | not included |

A model with a new `characteristic_exponent_i` and no `exponential_moment_bound` is taken to have every moment: the Chernoff bounds of COS, of
the binaries and of Carr–Madan are then wrong if it has not.

Open cases: `gradient_tolerance` can be exceeded for Kou with rare down jumps, where the end of the range moves fast with ``p``
([#173](https://github.com/rcalxrc08/FinancialFFT.jl/issues/173)); a certified bound for the derivatives of the series is studied in
[#151](https://github.com/rcalxrc08/FinancialFFT.jl/issues/151).

## Measured errors

The largest error of a smile over the tolerance, ``\varepsilon = 10^{-6}``, against `LewisMethod(1e-11)`. A value below 1 keeps the
promise; a value close to 1 wastes no evaluations.

```@example error_control
using Markdown, Printf

models = ["Merton" => MertonProcess(0.2, 0.5, -0.1, 0.15), "Kou" => KouProcess(0.2, 1.0, 0.4, 10.0, 5.0), "Variance Gamma" => VarianceGammaProcess(0.2, -0.15, 0.2),
          "Normal Inverse Gaussian" => NormalInverseGaussianProcess(0.2, -0.1, 0.2), "Heston" => HestonProcess(0.3, 0.2, 0.0, 1.5, -0.7, 0.04)]
ε = 1e-6
methods = [LewisMethod(ε), CarrMadanLewisMethod(ε), CarrMadanMethod(ε), CosMethod(ε), ControlVariate(LewisMethod(ε))]
smile = EuropeanOptionSmile(1.0, collect(70.0:10.0:140.0), fill(true, 8))
rows = map(models) do (name, model)
    exact = pricer(model, und, zero_rate, LewisMethod(1e-11), smile)
    errors = [maximum(abs, pricer(model, und, zero_rate, method, smile) .- exact) / ε for method in methods]
    "| $name | " * join([@sprintf("%.2f", e) for e in errors], " | ") * " |"
end
Markdown.parse(join(["| Model | Lewis | Carr–Madan–Lewis | Carr–Madan | COS | Control variate on Lewis |"; "|:--|:--|:--|:--|:--|:--|"; rows], "\n"))
```

The rules are in `src/02_range/extrema_computation_opt.jl` (range), `src/05_methods/fft_parameters.jl` (Lewis, Carr–Madan), `src/05_methods/cos.jl`
(COS), `src/05_methods/control_variate.jl` and `src/05_methods/plans.jl`, with the reasons of each choice in
[`references/decisions.md`](https://github.com/rcalxrc08/FinancialFFT.jl/blob/master/references/decisions.md): D-003 and D-025 (range), D-011 (trapezoidal
rule), D-022 and D-030 (COS), D-028 (plans), D-029 (control variate).
