# Price a smile or a surface

Every method prices European options and options that pay 1. Put all the strikes in one contract, and not in a loop: they share most of the work, so 101 strikes took 1.4 times as long as one.

- **One option**: `EuropeanOption(T, K)` is a call, and `EuropeanOption(T, K, false)` a put
- **Many strikes at one maturity**: `EuropeanOptionSmile(T, strikes, is_call)`
- **Many maturities**: `EuropeanOptionSurface(maturities, strikes, is_call)`, with a vector of strikes for each maturity
- **Options that pay 1**: the same three names with `Binary` in front

Another contract, such as a barrier option, gives a `MethodError`.

## One option

```@example payoffs
using FinancialFFT, FinancialMonteCarlo

model, method = MertonProcess(0.15, 0.5, -0.1, 0.15), CosMethod(1e-6)
und, rate = Underlying(100.0, 0.01), ZeroRate(0.02)
pricer(model, und, rate, method, EuropeanOption(1.0, 105.0))
```

## A smile

The flags say which options are calls. The result has a price for each strike:

```@example payoffs
smile = EuropeanOptionSmile(1.0, [90.0, 100.0, 110.0], [false, true, true])
pricer(model, und, rate, method, smile)
```

```@example payoffs
pays_one = BinaryEuropeanOptionSmile(1.0, [90.0, 100.0, 110.0], [false, true, true])
pricer(model, und, rate, method, pays_one)
```

## A surface

The strikes can differ from one maturity to the next. The result is one vector, the first maturity first:

```@example payoffs
strikes = [[95.0, 105.0], [90.0, 100.0, 110.0]]
is_call = [[false, true], [false, true, true]]
pricer(model, und, rate, method, EuropeanOptionSurface([0.5, 1.0], strikes, is_call))
```

## A list of different options

`pricer` does not take a vector of options. Broadcast it, with a dot:

```@example payoffs
options = [EuropeanOption(0.5, 100.0), BinaryEuropeanOption(1.0, 105.0), EuropeanOption(2.0, 110.0, false)]
pricer.(model, und, rate, method, options)
```
