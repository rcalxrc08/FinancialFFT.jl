```@raw html
<div class="fc-page-head">
<p class="fc-kicker"><span>Guide</span> Characteristic exponents and curves</p>
```

# Models and curves


```@raw html
</div>
```
## Supported processes

Every process is defined in FinancialMonteCarlo.jl and holds only its parameters: the spot and the dividend yield
are an `Underlying(S0, d)`, passed to `pricer` and `density` right after the model.

```@eval
Main.DocumentationFormulas.process_table()
```

The last column is the characteristic exponent ``\psi`` of the process (see [Characteristic exponents](#Characteristic-exponents)),
traced from the package's code at build time.

## Characteristic exponents

Every method prices from one function of the model: its characteristic exponent. For a Lévy process ``L`` (the log-return
without its drift), the Lévy–Khintchine theorem gives

```math
E\left[e^{u L_T}\right] = e^{T \psi(u)}, \qquad \phi_T(v) = E\left[e^{i v L_T}\right] = e^{T \psi(i v)},
```

for every ``u`` where the exponential moment is finite, and the characteristic function ``\phi_T`` on the real line.
`characteristic_exponent_i(u, process)` is ``\psi(u)``, the last column of the [table above](#Supported-processes). The
results below follow from it. They are not typed by hand: they are derived when this site is built with
[Symbolics.jl](https://github.com/JuliaSymbolics/Symbolics.jl), from the package's own `characteristic_exponent_i`
called on a process with symbolic parameters, and each one is checked numerically against the package before it is
shown.

### Martingale correction

The methods price the log-return ``X_T = \log(S_T / S_0) = (r - d) T - \psi(1) T + L_T``. The correction
``\psi(1)`` makes ``E[S_T] = S_0 e^{(r - d) T}``: the discounted price, with its dividends, is a martingale. It is
``\psi`` at ``u = 1``:

```@eval
Main.DocumentationFormulas.martingale_corrections()
```

The simulations of FinancialMonteCarlo.jl use the same drift, and the build checks that the two agree, so the Monte Carlo
and the Fourier prices of a model are prices of the same model.

### Skewness and kurtosis

``T \psi(u)`` is the cumulant generating function of ``L_T``, linear in ``T``: the cumulants of ``L_T`` are ``T c_n``,
with ``c_n = \psi^{(n)}(0)``. So the variance of ``L_T`` is ``c_2 T``, its skewness ``s / \sqrt{T}`` and its excess
kurtosis ``k / T``, with

```math
s = \frac{c_3}{c_2^{3/2}}, \qquad k = \frac{c_4}{c_2^2}.
```

A Lévy model is skewed and heavy tailed at short maturities and nearly Gaussian at long ones, whatever its parameters:
its smile flattens as the maturity grows, like ``1 / \sqrt{T}`` for the skew. A smile that stays steep at long
maturities needs a model that is not Lévy, such as Heston. The cumulants are derived by differentiating ``\psi``
symbolically, and checked against the Taylor expansion of `characteristic_exponent_i` computed by
[TaylorSeries.jl](https://github.com/JuliaDiff/TaylorSeries.jl):

```@eval
Main.DocumentationFormulas.shapes()
```

The cumulants are also the inputs of the usual truncation rule of the COS method, ``c_1 \pm L \sqrt{c_2 + \sqrt{c_4}}``.
The package bounds the tails with ``\psi`` itself instead (see [Truncation range](@ref)), within the strip below.

### Moments and the wings of the smile

``E[e^{u L_T}]`` is finite only on a strip ``-u_- < u < u_+`` around ``0``: the exponents above stop being defined where
the argument of a logarithm or of a square root, or a denominator, vanishes. The build finds these arguments in the
expression of ``\psi``, solves them for ``u``, and checks the result against `exponential_moment_bound`, the bound the
package uses for the truncation range of `CosMethod` and for the damping of `CarrMadanMethod`:

```@eval
Main.DocumentationFormulas.moment_strips()
```

The strip fixes the wings of the smile. Lee's moment formula (see [References](references.md#Models)) gives the slopes of
the implied total variance ``\sigma_{\text{imp}}^2(k) T`` in the log-strike ``k = \log(K / F)``:

```math
\limsup_{k \to +\infty} \frac{\sigma_{\text{imp}}^2(k) T}{k} = \beta(u_+ - 1), \qquad
\limsup_{k \to -\infty} \frac{\sigma_{\text{imp}}^2(k) T}{|k|} = \beta(u_-), \qquad
\beta(x) = 2 - 4 \left(\sqrt{x^2 + x} - x\right),
```

with ``\beta(\infty) = 0``: the wings of Black–Scholes and Merton grow slower than linearly, those of Kou, Variance
Gamma and Normal Inverse Gaussian linearly, steeper the narrower the strip. The slopes are the same at every maturity,
since the strip of a Lévy process does not depend on ``T``. `CarrMadanMethod` damps the call by ``e^{\alpha k}``, which
needs ``E[S_T^{1 + \alpha}]`` finite: the package caps its ``\alpha`` at ``(u_+ - 1) / 2``, halfway to the end of the
strip. At the parameters of the examples (computed with the package at build time):

```@eval
Main.DocumentationFormulas.wing_table()
```

Heston is not a Lévy process: its exponent is not linear in ``T``, it has no closed form cumulants of this kind, and its
strip shrinks as ``T`` grows (Andersen and Piterbarg, see [References](references.md#Models)). It is the formulation of
Albrecher et al., defined directly at each maturity.

### Mixture of lognormals

`LogNormalMixture` is not a Lévy process either. The price at ``T`` is lognormal with the volatility ``\eta_j`` with probability
``w_j``, each component with the same forward, so its exponent is the logarithm of a weighted sum, at each maturity:

```math
\log E\left[e^{u X_T}\right] = \log \sum_{j} w_j \, e^{\frac{\eta_j^2 T}{2} \left(u^2 - u\right)}, \qquad \sum_j w_j = 1.
```

It is ``0`` at ``u = 1``: every component is a martingale, and the drift correction vanishes. The package takes the component that
decays slowest out of the sum, so that no exponential overflows and the logarithm keeps its digits at the frequencies where the
others underflow. ``E[e^{u X_T}]`` is finite for every ``u``: the wings of the smile grow slower than linearly, as those of
Black–Scholes, whose implied volatility they approach at the largest ``\eta_j``. The price of any option is the weighted sum of
its Black–Scholes prices, which FinancialClosedForms.jl returns as `AnalyticMethod`: use it where the closed form exists, and the
Fourier methods for binaries, densities and smiles in one code path with the other models.

## Curves

`ZeroRate(r)` builds a flat curve. Non-constant zero rates and dividends are supported: an implied curve
is built at time zero, able to return the right implied zero/dividend at a given time without carrying
the integral structure of the curve. Multi-currency is not supported.

## Adding a model

A method only needs the characteristic exponent of the process. FinancialFFT implements it as a real
function of an imaginary argument, `ψ(v) = characteristic_exponent_i(v * im, process)`, so that drift and
martingale corrections can be computed without complex arithmetic:

```julia
function FinancialFFT.characteristic_exponent_i(imv, process::MyProcess)
    # characteristic exponent per unit of time, evaluated at imv
end
```

with `MyProcess` a subtype of `FinancialMonteCarlo.LevyProcess`, the type of the models whose log price has independent increments with a law that
depends only on the length of the step. The exponent is per unit of time (methods multiply it by `T`) and must not contain any drift: the methods add
the drift implied by the zero and dividend curves and the martingale correction `characteristic_exponent_i(1, process)`.
A vectorized variant `characteristic_exponent_vi` is defined next to each exponent in `src/04_charexp/charexp.jl`. The function is broadcast over arrays and
differentiated by every AD back-end, so it must be written generically, without type restrictions on `imv`.

Methods call `characteristic_exponent_i(imv, process, T)`, the log of ``E[\exp(imv\, X_T)]``, which for a
`LevyProcess` is the exponent above times `T`. A process that is not Lévy, such as Heston, has no exponent per unit of time and defines this
three argument method (and `characteristic_exponent_vi`) directly. A process with semi-heavy tails also needs
`exponential_moment_bound(process, mul[, T])`, which limits the [truncation range](@ref "Truncation range") of `CosMethod`: pass `T` when the bound
depends on the maturity, as the moment explosion of Heston does.
