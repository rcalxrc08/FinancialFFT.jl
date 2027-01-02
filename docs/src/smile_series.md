# Series of a smile

`CosMethod` and `LewisMethod` price each strike as a sum of many terms ``c_k \cos(k \theta + \varphi)``. All the strikes share the ``c_k``, and the package computes no cosine for each term. This page shows how, and why a smile costs little more than one option.

## The recurrence

The sum ``\sum_{k=0}^{N} c_k \cos(k \theta + \varphi)`` is the real part of ``e^{i \varphi} \sum_k c_k e^{i k \theta}``. The recurrence runs from the last term to the first,

```math
b_k = c_k + 2 \cos\theta \; b_{k+1} - b_{k+2}, \qquad b_{N+1} = b_{N+2} = 0,
```

and since ``\cos((k+1)\theta + \varphi) + \cos((k-1)\theta + \varphi) = 2 \cos\theta \cos(k\theta + \varphi)``, every ``b_k`` with ``k \geq 2`` drops out of the sum:

```math
\sum_{k=0}^{N} c_k \cos(k \theta + \varphi) = b_0 \cos\varphi - b_1 \cos(\varphi - \theta).
```

In a few lines, against the sum of the cosines:

```@example smile_series
function clenshaw(c, θ, φ)
    b1 = b2 = 0.0
    for k in lastindex(c):-1:2
        b1, b2 = muladd(2cos(θ), b1, c[k] - b2), b1
    end
    b0 = muladd(2cos(θ), b1, c[1] - b2)
    return muladd(b0, cos(φ), -b1 * cos(φ - θ))
end
c, θ, φ = [1 / k^2 for k in 1:200], 0.7, 0.3
clenshaw(c, θ, φ), sum(c[k] * cos(muladd(k - 1, θ, φ)) for k in 1:200)
```

Near ``\theta = 0``, which `LewisMethod` reaches at the money, the plain recurrence loses digits to cancellation. There
the package switches to Reinsch's form of the recurrence (Gentleman, 1969; Oliver, 1977), which keeps the error at the
level of rounding.

## Several strikes in one loop

Each step of the recurrence needs the result of the step before, so one strike leaves
most of the processor idle while it waits. The package runs four strikes in the same loop, and eight points for the
real series of [`CosDensityMethod`](@ref). The recurrences are independent, so the processor overlaps them (Fog,
*Instruction tables*).

## Derivatives of the sum

Zygote and Mooncake use derivative rules written for these sums, so they do not record the loop step
by step.

With ForwardDiff, ``\theta`` itself can carry derivatives: the range of `CosMethod` depends on the model parameters. The
derivative of the sum with respect to ``\theta`` is a series of the same kind, with coefficients ``i k c_k``. So the
package moves it into the coefficients, and the recurrence always runs with a plain number for ``\theta``.

On the GPU a smile is one broadcast over terms and strikes. A surface runs the same recurrence, once for each quote and all of them together, in blocks of 1024 terms: a block that starts at the term ``k_0`` is a sum of its own, times ``e^{i k_0 \theta}``.

## One range per strike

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
as in [The recurrence](@ref). A strike below its range (`l ≤ 0`) has a put of zero, one above it (`l ≥ W`) a put
that pays on the whole range, and the price is continuous between the cases.

With one range for the whole smile, wide enough for every strike, the width grew by `log(K_max / K_min)`, and `N` with it: up
to three times the terms at short maturities, where that spread is many standard deviations.
