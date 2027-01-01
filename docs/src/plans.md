# Price the same options many times

A tolerance costs some work: for every price the method looks for the right size. If you price the same strikes again with other parameters, a plan does that work once.

- **For one price**: use `pricer`
- **For many prices of the same strikes**: `init`, then `solve`
- **For a calibration**: [FinancialCalibrator.jl](https://rcalxrc08.github.io/FinancialCalibrator.jl/) uses a plan for you

```@example plans
using FinancialFFT, FinancialMonteCarlo

und, rate = Underlying(100.0, 0.01), ZeroRate(0.02)
model = KouProcess(0.2, 0.5, 0.4, 10.0, 15.0)
smile = EuropeanOptionSmile(1.0, [90.0, 100.0, 110.0], [false, true, true])

plan = init(CosMethod(1e-6), model, und, rate)
solve(plan, smile)   # chooses the size, and keeps it
```

`with_model` gives the plan for other parameters, and `with_market` for another spot or rate:

```@example plans
other = KouProcess(0.25, 0.5, 0.4, 10.0, 15.0)
solve(with_model(plan, other), smile)
```

The next prices were 3 to 5 times faster than `pricer` with `CosMethod(1e-6)`, in tests on Kou, Merton, Normal Inverse Gaussian and Heston. In Variance Gamma the gain is small, because there most of the time is the price itself. With a fixed size, such as `CosMethod(2^12)`, a plan saves nothing.

## Differentiate through a plan

A plan takes the numbers of a differentiation package as parameters:

```@example plans
using ForwardDiff
total(p) = sum(solve(with_model(plan, KouProcess(p[1], p[2], 0.4, 10.0, 15.0)), smile))
ForwardDiff.gradient(total, [0.2, 0.5])
```

## When the parameters move far

The size was chosen for the first parameters. **If the parameters move far from them, the error can be larger than the tolerance**, and there is no warning. `widen!` checks the size, makes it larger if needed, and says if it did:

```@example plans
calm = with_model(plan, KouProcess(0.05, 0.5, 0.4, 10.0, 15.0))
FinancialMonteCarlo.widen!(calm, smile)
```

```@example plans
FinancialMonteCarlo.widen!(calm, smile)   # now it is right
```

Call it from time to time in a long calibration, and before you use the last prices. [Error control](error_control.md#Sizes-kept-by-a-plan) has the rule.
